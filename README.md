# sub2ass

VobSub (`.sub` + `.idx`) / PGS (`.sup`) 이미지 자막을 **GLM-OCR**로 텍스트 인식해 `.ass` 자막 파일로 변환하는 도구입니다.

---

## 특징

- **PGS (.sup)** — Blu-ray 자막 완벽 지원. `composition_object_count == 0` 이벤트를 감지해 **정확한 end 타이밍** 추출
- **VobSub (.sub + .idx)** — MPEG PS 팩 파싱 + 2비트 RLE 디코딩
- **GLM-OCR** (`zai-org/GLM-OCR`) — Tesseract 없이 딥러닝 OCR, 언어 자동 감지
- GPU 자동 감지 (`device_map="auto"`)

---

## 요구사항

### Python 패키지

```bash
pip install pillow transformers torch torchvision accelerate
```

### 모델 다운로드

```bash
huggingface-cli download zai-org/GLM-OCR
```

> 모델은 `~/.cache/huggingface`에 자동으로 저장됩니다.

---

## 사용법

```bash
# PGS (Blu-ray .sup)
python3 sub2ass.py movie.sup

# VobSub (.sub + .idx, 같은 폴더에 있어야 함)
python3 sub2ass.py movie.sub

# 출력 파일명 지정
python3 sub2ass.py movie.sup -o output.ass
```

---

## 옵션

| 옵션 | 설명 |
|------|------|
| `input` | 변환할 `.sup` 또는 `.sub` 파일 경로 |
| `-o`, `--output` | 출력 `.ass` 파일 경로 (기본값: 입력 파일명.ass) |
| `--lang` | 레거시 옵션 — GLM-OCR은 언어 자동 감지하므로 불필요 |

---

## 동작 원리

### PGS 타이밍 처리

PGS 포맷은 자막 표시와 소거를 별도의 DisplaySet(DS)으로 전송합니다.

```
DS [ composition_object_count > 0 ]  →  자막 표시 시작  (start_ms)
DS [ composition_object_count == 0 ] →  자막 소거       (end_ms)  ← 핵심
```

`count == 0` DS가 없이 다음 자막이 바로 이어지는 경우엔 `next_ds.pts - 1ms`를 end로 사용하고, 마지막 자막은 `start + 3000ms`를 fallback으로 씁니다.

### 처리 흐름

```
.sup / .sub 파일
      ↓
  이미지 추출 (PGS RLE 디코딩)
      ↓
  GLM-OCR 텍스트 인식 (3배 확대 후 처리)
      ↓
  .ass 파일 출력
```

---

## 출력 형식

ASS v4.00+, UTF-8 인코딩. 기본 스타일:

- 폰트: Arial 40pt, 흰색, 아웃라인 있음
- 정렬: 화면 하단 중앙
- 해상도 기준: 1280×720

---

## 주의사항

- VobSub는 `.sub`와 `.idx`가 **같은 폴더에 같은 이름**으로 있어야 합니다.
- GLM-OCR 모델은 첫 실행 시 인터넷에서 자동 다운로드됩니다 (약 수 GB).
- GPU가 없으면 CPU로 동작하지만 속도가 매우 느립니다.
