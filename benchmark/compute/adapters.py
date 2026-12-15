"""benchmark/ 평가 틀을 쓰지 않는 브랜치의 모델을 같은 틀 위에 얹는다.

대부분의 모델 브랜치는 benchmark/models/에 래퍼를 두고 run_eval로 평가한다.
TIPSv2 브랜치(test/tipsv2-l-14)는 그 이전 구조(embedding/models/ + eval/)라
그대로는 같은 조건으로 돌릴 수 없다. 그래서 **모델 코드만** 그 브랜치에서 가져와
host 브랜치의 워크트리에 래퍼로 넣고, 레지스트리·config에 한 줄씩 추가한다.
모델 코드는 브랜치 것을 고치지 않고 쓴다(임포트 경로와 revision 고정만 바꾼다).

ID-Sim DINOv2 ViT-B/14는 전용 브랜치가 없다. ID-Sim 브랜치의 래퍼를 같은 방식으로
host에 얹고 config만 DINOv2 백본으로 바꿔 돌린다.
"""

import json
import re
from pathlib import Path

from benchmark.compute import worktree as wt


def _register(worktree: Path, key: str, module: str, cls: str):
    path = worktree / "benchmark" / "models" / "__init__.py"
    text = path.read_text(encoding="utf-8")
    if f'"{key}"' in text:
        return
    new, n = re.subn(r"(_REGISTRY\s*=\s*\{\n)", rf'\1    "{key}": ("{module}", "{cls}"),\n',
                     text, count=1)
    if n != 1:
        raise RuntimeError(f"{path}에서 _REGISTRY를 찾지 못했습니다")
    path.write_text(new, encoding="utf-8")


def _add_config(worktree: Path, key: str, entry: dict):
    path = worktree / "benchmark" / "config.json"
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("models", {})[key] = entry
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def tipsv2(spec: dict):
    """TIPSv2: embedding/models/tipsv2.py를 benchmark 래퍼로 옮긴다."""
    branch = spec["branch"]
    source = wt.show(branch, "embedding/models/tipsv2.py")
    if source is None:
        raise RuntimeError(f"origin/{branch}에 embedding/models/tipsv2.py가 없습니다")
    if "from ..base import ImageEmbeddingModel" not in source:
        raise RuntimeError("tipsv2.py의 임포트 구조가 바뀌었습니다. 어댑터를 확인하세요")
    source = source.replace("from ..base import ImageEmbeddingModel",
                            "from embedding.base import ImageEmbeddingModel")
    # 원본은 revision을 받지 않아 HF 최신 커밋을 따라간다. 팀 규칙대로 고정한다.
    source, n_pinned = re.subn(r"cache_dir=cache_dir\)",
                               'cache_dir=cache_dir, revision=self.model_cfg.get("revision"))',
                               source)

    branch_cfg = json.loads(wt.show(branch, "embedding/config.json") or "{}")
    entry = dict(branch_cfg.get("models", {}).get("tipsv2", {}))
    entry.update(spec.get("adapter_config", {}))
    if not entry.get("revision") or not n_pinned:
        raise RuntimeError("TIPSv2 revision을 고정하지 못했습니다 (lineup.json adapter_config)")

    def overlay(worktree: Path):
        (worktree / "benchmark" / "models" / "tipsv2.py").write_text(source, encoding="utf-8")
        _register(worktree, spec["key"], "tipsv2", "TipsV2")
        _add_config(worktree, spec["key"], entry)

    return overlay


_IDSIM_BACKBONE_OLD = (
    '        ckpt = cache_dir / "checkpoints" / DINO_CHECKPOINTS[backbone]["filename"]\n'
    '        self._backbone_source = self._ensure_backbone(ckpt, backbone, DINOV3_HUB_REPO)\n'
)
_IDSIM_BACKBONE_NEW = (
    '        if backbone.startswith("dinov2"):\n'
    '            # DINOv2 베이스는 공개 가중치라 id_sim이 torch.hub로 직접 받는다.\n'
    '            self._backbone_source = "torch.hub facebookresearch/dinov2 (공개 가중치)"\n'
    '        else:\n'
    '            ckpt = cache_dir / "checkpoints" / DINO_CHECKPOINTS[backbone]["filename"]\n'
    '            self._backbone_source = self._ensure_backbone(ckpt, backbone, DINOV3_HUB_REPO)\n'
)


def id_sim(spec: dict):
    """ID-Sim 다른 백본: ID-Sim 브랜치의 래퍼를 그대로 쓰고 설정만 바꾼다.

    브랜치의 래퍼는 DINOv3(Meta gated) 베이스 가중치를 준비하는 단계가 있어
    DINOv2 변형에서는 KeyError가 난다. DINOv2일 때만 그 단계를 건너뛰게 한다.
    임베딩 계산(cls 모드, 448 bicubic, mlp_cls)은 브랜치 코드 그대로다.
    """
    branch = spec["branch"]
    source = wt.show(branch, "benchmark/models/id_sim.py")
    if source is None:
        raise RuntimeError(f"origin/{branch}에 benchmark/models/id_sim.py가 없습니다")
    if _IDSIM_BACKBONE_OLD not in source:
        raise RuntimeError("id_sim.py의 베이스 가중치 준비 코드가 바뀌었습니다. 어댑터를 확인하세요")
    source = source.replace(_IDSIM_BACKBONE_OLD, _IDSIM_BACKBONE_NEW)

    branch_cfg = json.loads(wt.show(branch, "benchmark/config.json") or "{}")
    base_key = spec.get("adapter_base", "id_sim_dinov3_vitl16")
    entry = dict(branch_cfg.get("models", {}).get(base_key, {}))
    if not entry:
        raise RuntimeError(f"origin/{branch} config에 '{base_key}' 설정이 없습니다")
    entry.pop("backbone_fallback", None)          # DINOv3 전용 설정
    entry.update(spec.get("adapter_config", {}))
    for need in ("hf_id", "revision", "id_sim_type", "embed_dim"):
        if not entry.get(need):
            raise RuntimeError(f"ID-Sim 어댑터 설정에 {need}가 없습니다 (lineup.json adapter_config)")

    def overlay(worktree: Path):
        (worktree / "benchmark" / "models" / "id_sim.py").write_text(source, encoding="utf-8")
        _register(worktree, spec["key"], "id_sim", "IDSim")
        _add_config(worktree, spec["key"], entry)

    return overlay


ADAPTERS = {"tipsv2": tipsv2, "id_sim": id_sim}


def overlay_for(spec: dict):
    """lineup 항목에 맞는 overlay 함수. 어댑터가 없으면 None."""
    name = spec.get("adapter")
    if not name:
        return None
    if name not in ADAPTERS:
        raise KeyError(f"알 수 없는 어댑터 '{name}' (사용 가능: {sorted(ADAPTERS)})")
    return ADAPTERS[name](spec)
