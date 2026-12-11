"""ID-Sim (DINOv3 ViT-L/16 + LoRA) 임베딩 래퍼.

CVPR 2026, MIT CSAIL / Adobe Research. 공식 패키지(`id_sim`)를 그대로 불러 쓰고,
공식 기본 채점 방식인 `mode="cls"`의 임베딩을 이미지당 벡터 1개로 사용한다.

    마지막 블록 출력의 CLS(최종 norm 이전) -> mlp_cls -> 평균 제거 + L2 정규화  (1024차원)

공식 거리가 `1 - cosine(cls_a, cls_b)`이므로, 이 벡터로 코사인 검색을 하면
공식 `model(a, b, mode="cls")` 순위와 같다. patch(Sinkhorn) 거리는 이미지 쌍마다
계산해야 해서 벡터 검색 파이프라인에 넣을 수 없으므로 쓰지 않는다.

전처리도 공식과 같다: 448x448 bicubic 리사이즈(종횡비 무시) -> ToTensor.
ImageNet 정규화는 모델 내부(`embed`)에서 한다.

## 베이스 가중치

ID-Sim은 LoRA 어댑터와 MLP 헤드만 배포하고 DINOv3 ViT-L/16 베이스는 Meta gated다.
`<cache_dir>/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`를 찾는다.

  1. Meta에서 받은 공식 파일이 그 자리에 있으면 그대로 쓴다.
  2. 없으면 timm이 공개 배포하는 같은 가중치(`backbone_fallback`)를 받아
     Meta 원본 키 이름으로 되돌려 그 자리에 저장한다. (라이선스는 동일하게 DINOv3 License)

어느 쪽을 썼는지는 결과 JSON의 model_metadata.backbone_source에 남는다.
"""

from pathlib import Path

import torch

from embedding.base import ImageEmbeddingModel

_ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors",
                  "mlp_cls.pth", "mlp_patch.pth"]
_SOURCE_MARK = "BACKBONE_SOURCE.txt"


def _timm_to_meta_state_dict(timm_sd: dict, reference_sd: dict) -> dict:
    """timm(Eva) 키 이름의 DINOv3 가중치를 Meta 원본 키 이름으로 되돌린다.

    timm의 checkpoint_filter_fn(원본 -> timm)을 거꾸로 적용한 것이다.
    reference_sd는 가중치 없이 만든 Meta 모델의 state_dict로, 체크포인트에 없는
    고정 버퍼(RoPE periods, bias_mask)와 추론에 쓰이지 않는 mask_token을 채우고
    키·shape이 정확히 맞는지 검사하는 데 쓴다.
    """
    out = {}
    for k, v in timm_sd.items():
        if k.endswith(".attn.q_bias"):
            prefix = k[: -len("q_bias")]
            q, vb = v, timm_sd[prefix + "v_bias"]
            # 원본은 qkv 하나의 bias이고 k 부분은 항상 0으로 마스킹된다.
            out[prefix + "qkv.bias"] = torch.cat([q, torch.zeros_like(q), vb])
            continue
        if k.endswith(".attn.v_bias"):
            continue
        k = k.replace("reg_token", "storage_tokens")
        k = k.replace(".gamma_1", ".ls1.gamma").replace(".gamma_2", ".ls2.gamma")
        out[k] = v

    filled = []
    for k, ref in reference_sd.items():
        if k in out:
            continue
        if k.endswith(("rope_embed.periods", ".bias_mask")) or k == "mask_token":
            out[k] = ref.clone()
            filled.append(k)

    missing = sorted(set(reference_sd) - set(out))
    extra = sorted(set(out) - set(reference_sd))
    if missing or extra:
        raise RuntimeError(f"DINOv3 키 변환 불일치: 누락 {missing[:5]} / 초과 {extra[:5]}")
    for k, ref in reference_sd.items():
        if out[k].shape != ref.shape:
            raise RuntimeError(f"DINOv3 shape 불일치 {k}: {tuple(out[k].shape)} != {tuple(ref.shape)}")
        out[k] = out[k].to(ref.dtype)
    return out


class IDSim(ImageEmbeddingModel):
    """ID-Sim dinov3_vitl16_cls_patch, cls 모드 (1024차원)."""

    def __init__(self, model_name: str, cfg: dict):
        super().__init__(model_name, cfg)
        try:
            from id_sim import id_sim
            from id_sim.config import ALL_ID_SIM_CONFIGS, DINO_CHECKPOINTS, DINOV3_HUB_REPO
        except ImportError as exc:
            raise ImportError(
                "id_sim 패키지가 없습니다. benchmark/requirements.txt의 설치 명령을 실행하세요."
            ) from exc
        from huggingface_hub import snapshot_download
        from torchvision import transforms

        mc = self.model_cfg
        self._hf_id = mc["hf_id"]
        self._revision = mc.get("revision")
        self._type = mc.get("id_sim_type", "dinov3_vitl16_cls_patch")
        self._embed_dim = mc["embed_dim"]
        self._pooling = mc.get("pooling", "cls")
        if self._pooling != "cls":
            raise ValueError("ID-Sim 래퍼는 pooling='cls'만 지원합니다 (공식 기본 채점 모드)")

        sim_cfg = ALL_ID_SIM_CONFIGS[self._type]
        self._img_size = sim_cfg["img_size"]
        cache_dir = Path(mc.get("cache_dir", "./model_cache/id_sim"))

        # 어댑터는 revision을 고정해서 미리 받아 둔다. 파일이 있으면 id_sim은 다시 받지 않는다.
        snapshot_download(self._hf_id, revision=self._revision,
                          local_dir=str(cache_dir / self._type),
                          allow_patterns=_ADAPTER_FILES)

        backbone = sim_cfg["model_type"]
        ckpt = cache_dir / "checkpoints" / DINO_CHECKPOINTS[backbone]["filename"]
        self._backbone_source = self._ensure_backbone(ckpt, backbone, DINOV3_HUB_REPO)

        self._model, _ = id_sim(pretrained=True, device=self.device,
                                cache_dir=str(cache_dir), id_sim_type=self._type)
        self._model.eval()
        self._transform = transforms.Compose([
            transforms.Resize((self._img_size, self._img_size),
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    def _ensure_backbone(self, ckpt: Path, backbone: str, hub_repo: str) -> str:
        mark = ckpt.parent / _SOURCE_MARK
        if ckpt.exists():
            return mark.read_text().strip() if mark.exists() else "meta-official"

        fb = self.model_cfg.get("backbone_fallback")
        if not fb:
            raise FileNotFoundError(
                f"DINOv3 베이스 가중치가 없습니다: {ckpt}\n"
                "Meta에서 받아 그 자리에 두거나 config에 backbone_fallback을 설정하세요."
            )
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        print(f"[id_sim] 공식 DINOv3 가중치가 없어 {fb['hf_id']}에서 받아 변환합니다")
        src = hf_hub_download(fb["hf_id"], "model.safetensors", revision=fb.get("revision"),
                              cache_dir=str(ckpt.parent.parent / "timm_src"))
        reference = torch.hub.load(hub_repo, backbone, pretrained=False, trust_repo=True)
        state = _timm_to_meta_state_dict(load_file(src), reference.state_dict())
        reference.load_state_dict(state, strict=True)

        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, ckpt)
        source = f"{fb['hf_id']}@{fb.get('revision')} (timm->meta 키 변환)"
        mark.write_text(source + "\n")
        return source

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def model_metadata(self) -> dict:
        return {"hf_id": self._hf_id, "revision": self._revision,
                "id_sim_type": self._type, "pooling": self._pooling,
                "img_size": self._img_size, "backbone_source": self._backbone_source}

    def preprocess(self, pil_image):
        img = pil_image if pil_image.mode == "RGB" else pil_image.convert("RGB")
        return self._transform(img)

    @torch.no_grad()
    def _embed_raw(self, batch):
        # 반환값은 이미 평균 제거 + L2 정규화돼 있다. base.embed의 재정규화는 값을 바꾸지 않는다.
        return self._model.embed(batch, mode="cls")["cls"].clone()
