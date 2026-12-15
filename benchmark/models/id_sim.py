"""ID-Sim (CVPR 2026, arXiv 2604.05039) 이미지 임베딩 래퍼.

공식 저장소 https://github.com/JuliaChae/id_sim 의 패키지를 그대로 쓴다.
    pip install --no-deps geomloss "git+https://github.com/JuliaChae/id_sim.git@1985c3e"
(--no-deps: pyproject가 torch<2.12 등을 요구해 기존 환경을 건드리지 않게 한다.
 추론에 실제로 필요한 것은 torch, torchvision, peft, geomloss, huggingface_hub뿐이다.)

구조: DINO 백본 + LoRA 어댑터 + CLS용 MLP 헤드. 대규모 벡터 검색에 쓸 수 있도록
CLS 임베딩만 쓴다(mode="cls"). 패치 임베딩은 Sinkhorn 매칭 전용이라 쓰지 않는다.
공식 기본값대로 normalize_embeds=True(평균 제거 후 L2 정규화)를 유지한다.

전처리는 공식 id_sim()의 preprocess와 같다: (S, S) bicubic squash resize + ToTensor.
ImageNet mean/std 정규화는 모델 내부(PerceptualModel._preprocess)에서 한다.
공식 기본 해상도 S는 448이고, config의 image_size로 바꿀 수 있다(속도 비교용).

어댑터 가중치는 revision을 고정해 직접 받는다(공식 로더는 revision 인자가 없다).
DINOv2 백본은 torch.hub가 공개 가중치를 자동으로 받는다. DINOv3 백본은 Meta gated라
<cache_dir>/checkpoints/ 에 직접 넣어야 한다.
"""

from pathlib import Path

import torch

from embedding.base import ImageEmbeddingModel


class IDSim(ImageEmbeddingModel):
    def __init__(self, model_name: str, cfg: dict):
        super().__init__(model_name, cfg)
        from huggingface_hub import snapshot_download
        from id_sim import id_sim
        from id_sim.config import ALL_ID_SIM_CONFIGS, ID_SIM_WEIGHTS
        from torchvision import transforms

        self._type = self.model_cfg["id_sim_type"]
        self._revision = self.model_cfg.get("revision")
        if not self._revision:
            raise ValueError(f"config.json의 models.{model_name}에 revision을 지정하세요.")
        cache_dir = Path(self.model_cfg.get("cache_dir", "./model_cache/id_sim"))
        spec = ID_SIM_WEIGHTS[self._type]
        self._hf_id = spec["repo_id"]

        # 공식 로더가 찾는 위치(<cache_dir>/<id_sim_type>/)에 고정 revision으로 미리 받는다
        snapshot_download(repo_id=self._hf_id, revision=self._revision,
                          local_dir=str(cache_dir / self._type),
                          allow_patterns=spec["allow_patterns"])

        model, _ = id_sim(pretrained=True, device=self.device, cache_dir=str(cache_dir),
                          normalize_embeds=True, id_sim_type=self._type)
        self._model = model.eval()

        default_size = ALL_ID_SIM_CONFIGS[self._type]["img_size"]
        self._image_size = int(self.model_cfg.get("image_size", default_size))
        self._transform = transforms.Compose([
            transforms.Resize((self._image_size, self._image_size),
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

        with torch.no_grad():
            dummy = torch.zeros(1, 3, self._image_size, self._image_size, device=self.device)
            actual_dim = int(self._embed_raw(dummy).shape[-1])
        declared = self.model_cfg.get("embed_dim")
        if declared is not None and int(declared) != actual_dim:
            raise ValueError(f"config의 embed_dim({declared})이 실제 출력({actual_dim})과 다릅니다")
        self._embed_dim = actual_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def model_metadata(self) -> dict:
        return {
            "hf_id": self._hf_id,
            "revision": self._revision,
            "id_sim_type": self._type,
            "pooling": "cls + mlp_cls head (mean-centered)",
            "image_size": self._image_size,
            "preprocess": "squash resize bicubic + ImageNet mean/std (공식 id_sim preprocess)",
        }

    def preprocess(self, pil_image):
        img = pil_image if pil_image.mode == "RGB" else pil_image.convert("RGB")
        return self._transform(img)

    @torch.no_grad()
    def _embed_raw(self, batch):
        return self._model.embed(batch, mode="cls")["cls"]
