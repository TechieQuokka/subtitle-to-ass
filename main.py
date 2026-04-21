#!/usr/bin/env python3
"""
sub2ass.py — VobSub (.sub+.idx) / PGS (.sup) → GLM-OCR → ASS converter
Usage:
    python3 sub2ass.py input.sub       # VobSub
    python3 sub2ass.py input.sup       # PGS (Blu-ray)
    python3 sub2ass.py input.sup -o output.ass

Requirements:
    pip install pillow transformers torch torchvision accelerate
    (모델은 HuggingFace 기본 캐시 ~/.cache/huggingface 에서 자동 로드)
    모델 다운로드: hf download zai-org/GLM-OCR
"""

import struct
import os
import sys
import argparse
from pathlib import Path
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


# ──────────────────────────────────────────────
# GLM-OCR 모델 로드 (전역 1회만)
# ──────────────────────────────────────────────

MODEL_ID = "zai-org/GLM-OCR"

print(f"[GLM-OCR] 모델 로드 중: {MODEL_ID}")
print(f"[GLM-OCR] HF 캐시 경로: {os.path.expanduser('~/.cache/huggingface')}")

_processor = AutoProcessor.from_pretrained(MODEL_ID)
_model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
)
_model.eval()
print("[GLM-OCR] 모델 로드 완료!\n")


# ──────────────────────────────────────────────
# IDX 파싱: 타이밍 + 팔레트 + 오프셋 추출
# ──────────────────────────────────────────────

def parse_idx(idx_path):
    """
    .idx 파일에서 팔레트, 해상도, 자막 타이밍/오프셋 파싱
    Returns: (palette, size, entries)
    """
    palette = []
    size = (720, 480)
    entries = []

    with open(idx_path, 'r', encoding='latin-1') as f:
        for line in f:
            line = line.strip()

            if line.startswith('palette:'):
                colors = line[len('palette:'):].strip().split(',')
                for c in colors:
                    c = c.strip()
                    if len(c) == 6:
                        r = int(c[0:2], 16)
                        g = int(c[2:4], 16)
                        b = int(c[4:6], 16)
                        palette.append((r, g, b))

            elif line.startswith('size:'):
                parts = line[len('size:'):].strip().split('x')
                if len(parts) == 2:
                    size = (int(parts[0]), int(parts[1]))

            elif line.startswith('timestamp:'):
                # timestamp: 00:00:01:234, filepos: 0000000000
                try:
                    ts_part, pos_part = line.split(',')
                    ts = ts_part.split(':', 1)[1].strip()   # HH:MM:SS:mmm
                    pos = int(pos_part.split(':')[1].strip(), 16)

                    h, m, s, ms = ts.split(':')
                    time_ms = (int(h)*3600 + int(m)*60 + int(s)) * 1000 + int(ms)
                    entries.append({'time_ms': time_ms, 'offset': pos})
                except Exception:
                    pass

    return palette, size, entries


# ──────────────────────────────────────────────
# SUB 파싱: MPEG PS 팩에서 SPU 페이로드 추출
# ──────────────────────────────────────────────

def read_sub_packet(sub_data, offset):
    """
    offset 위치의 MPEG PS 팩을 읽어 SPU 페이로드 반환.
    여러 팩에 걸쳐 있으면 이어붙임.
    """
    spu_payload = b''
    expected_spu_size = None
    pos = offset

    for _ in range(64):  # 무한루프 방지
        if pos + 14 > len(sub_data):
            break
        if sub_data[pos:pos+4] != b'\x00\x00\x01\xba':
            break

        # Pack header (MPEG-2): 14바이트 + stuffing
        stuffing = sub_data[pos + 13] & 0x07
        pack_header_len = 14 + stuffing
        pos += pack_header_len

        if pos + 6 > len(sub_data):
            break
        if sub_data[pos:pos+3] != b'\x00\x00\x01':
            break

        stream_id = sub_data[pos + 3]
        if stream_id != 0xBD:  # private stream 1 (subtitle)
            break

        pes_len = struct.unpack('>H', sub_data[pos+4:pos+6])[0]
        pes_start = pos
        pos += 6

        # PES 헤더 건너뛰기
        pes_header_data_len = sub_data[pos + 2]
        payload_start = pos + 3 + pes_header_data_len + 1  # +1: subtitle stream number
        payload_end = pes_start + 6 + pes_len

        if payload_end > len(sub_data):
            payload_end = len(sub_data)

        spu_payload += sub_data[payload_start:payload_end]

        if expected_spu_size is None and len(spu_payload) >= 2:
            expected_spu_size = struct.unpack('>H', spu_payload[0:2])[0]

        pos = payload_end
        if expected_spu_size and len(spu_payload) >= expected_spu_size:
            break

    return spu_payload if spu_payload else None


# ──────────────────────────────────────────────
# VobSub RLE 디코딩
# ──────────────────────────────────────────────

def decode_rle(rle_data, width, height):
    """VobSub 2비트 RLE → 픽셀 색상 인덱스 배열"""
    pixels = [0] * (width * height)
    nibbles = []
    for byte in rle_data:
        nibbles.append((byte >> 4) & 0xF)
        nibbles.append(byte & 0xF)

    ni = 0

    def next_nibble():
        nonlocal ni
        val = nibbles[ni] if ni < len(nibbles) else 0
        ni += 1
        return val

    def get_run():
        n1 = next_nibble()
        if n1 >= 4:
            return (n1 >> 2), (n1 & 0x3)
        n2 = next_nibble()
        if n1 >= 1:
            length = (n1 << 2) | (n2 >> 2)
            color = n2 & 0x3
            return length, color
        n3 = next_nibble()
        n4 = next_nibble()
        length = (n2 << 6) | (n3 << 2) | (n4 >> 2)
        color = n4 & 0x3
        if length == 0:
            length = width
        return length, color

    for field in range(2):
        row = field
        col = 0
        if field == 1 and ni % 2 != 0:
            ni += 1

        while row < height:
            if ni >= len(nibbles):
                break
            length, color = get_run()
            for _ in range(length):
                if col < width and row < height:
                    pixels[row * width + col] = color
                col += 1
            if col >= width:
                col = 0
                row += 2

    return pixels


# ──────────────────────────────────────────────
# SPU → PIL Image
# ──────────────────────────────────────────────

def spu_to_image(spu_data, palette):
    """SPU 바이트 데이터 → RGBA PIL Image"""
    if len(spu_data) < 4:
        return None

    spu_size    = struct.unpack('>H', spu_data[0:2])[0]
    rle_offset  = struct.unpack('>H', spu_data[2:4])[0]
    ctrl_data   = spu_data[4:rle_offset] if rle_offset > 4 else b''

    # 기본값
    x1, y1, x2, y2 = 0, 0, 100, 32
    alpha     = [0, 15, 15, 15]
    color_idx = [0, 1, 2, 3]
    field1_off = rle_offset
    field2_off = rle_offset + 2

    ci = 0
    while ci < len(ctrl_data):
        cmd = ctrl_data[ci]; ci += 1
        if cmd == 0x03 and ci + 1 < len(ctrl_data):   # palette
            b = struct.unpack('>H', ctrl_data[ci:ci+2])[0]
            color_idx = [(b >> 12) & 0xF, (b >> 8) & 0xF, (b >> 4) & 0xF, b & 0xF]
            ci += 2
        elif cmd == 0x04 and ci + 1 < len(ctrl_data): # alpha
            b = struct.unpack('>H', ctrl_data[ci:ci+2])[0]
            alpha = [(b >> 12) & 0xF, (b >> 8) & 0xF, (b >> 4) & 0xF, b & 0xF]
            ci += 2
        elif cmd == 0x05 and ci + 5 < len(ctrl_data): # coordinates
            d = ctrl_data[ci:ci+6]
            x1 = (d[0] << 4) | (d[1] >> 4)
            x2 = ((d[1] & 0xF) << 8) | d[2]
            y1 = (d[3] << 4) | (d[4] >> 4)
            y2 = ((d[4] & 0xF) << 8) | d[5]
            ci += 6
        elif cmd == 0x06 and ci + 3 < len(ctrl_data): # RLE offsets
            field1_off = struct.unpack('>H', ctrl_data[ci:ci+2])[0]
            field2_off = struct.unpack('>H', ctrl_data[ci+2:ci+4])[0]
            ci += 4
        elif cmd == 0xFF:
            break
        else:
            ci += 1

    width  = max(x2 - x1 + 1, 1)
    height = max(y2 - y1 + 1, 1)

    if width > 1920 or height > 1080:
        width, height = 720, 64

    rle_data = spu_data[rle_offset:]

    try:
        pixels = decode_rle(rle_data, width, height)
    except Exception:
        return None

    pal = palette if len(palette) >= 4 else [
        (0, 0, 0), (255, 255, 255), (128, 128, 128), (64, 64, 64)
    ]

    img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    pix = img.load()

    for y in range(height):
        for x in range(width):
            idx    = pixels[y * width + x] if (y * width + x) < len(pixels) else 0
            ci_val = color_idx[idx] if idx < 4 else 0
            a_val  = alpha[idx]     if idx < 4 else 0
            r, g, b = pal[ci_val] if ci_val < len(pal) else (255, 255, 255)
            pix[x, y] = (r, g, b, int(a_val / 15 * 255))

    return img


# ──────────────────────────────────────────────
# PGS (.sup) 파서 — 수정판
# ──────────────────────────────────────────────
#
# [핵심 수정]
# PGS DisplaySet(DS) 구조:
#   - PCS (0x16): 타이밍 + composition_object_count 포함
#     * count > 0  → 자막 표시 시작 (start event)
#     * count == 0 → 자막 지우기 (end event) ← 기존 코드에서 무시하던 부분!
#   - PDS (0x14): 팔레트
#   - ODS (0x15): 비트맵
#   - END (0x80): DS 완료
#
# 수정 전: END마다 flush → 이미지 없으면 버림 (end time 소실)
# 수정 후: PCS에서 count==0을 감지 → 직전 pending event의 end_ms 기록
# ──────────────────────────────────────────────

def parse_sup(sup_path):
    """
    PGS .sup 파일 파싱 → list of {'start_ms', 'end_ms', 'image'}
    end_ms는 PCS count==0 이벤트에서 정확히 추출.
    """
    MAGIC = b'PG'

    with open(sup_path, 'rb') as f:
        data = f.read()

    pos = 0

    # DS 단위로 수집
    # ds = {'pts': int, 'is_empty': bool, 'palette': dict, 'obj_data': bytes, 'obj_w': int, 'obj_h': int}
    display_sets = []

    cur_pts       = 0
    is_empty_pcs  = False
    palette       = {}
    obj_data      = b''
    obj_w         = 0
    obj_h         = 0
    obj_id        = -1

    while pos + 13 <= len(data):
        if data[pos:pos+2] != MAGIC:
            pos += 1
            continue

        pts_raw  = struct.unpack('>I', data[pos+2:pos+6])[0]
        pts_ms   = pts_raw // 90
        seg_type = data[pos+10]
        seg_len  = struct.unpack('>H', data[pos+11:pos+13])[0]
        payload  = data[pos+13: pos+13+seg_len]
        pos     += 13 + seg_len

        # ── PCS (0x16): 타이밍 + empty 여부 ──────────
        if seg_type == 0x16:
            cur_pts = pts_ms
            # composition_object_count: PCS payload 오프셋 8번째 바이트
            # PCS layout: video_w(2) video_h(2) frame_rate(1) comp_num(2) comp_state(1) palette_update(1) palette_id(1) comp_obj_count(1) ...
            if len(payload) >= 11:
                comp_obj_count = payload[10]
                is_empty_pcs   = (comp_obj_count == 0)
            else:
                is_empty_pcs = False

        # ── PDS (0x14): 팔레트 ────────────────────────
        elif seg_type == 0x14:
            pi = 2
            while pi + 4 < len(payload):
                idx = payload[pi]
                y_  = payload[pi+1]
                cb  = payload[pi+2]
                cr  = payload[pi+3]
                a   = payload[pi+4]
                pi += 5
                r = int(max(0, min(255, y_ + 1.402  * (cr - 128))))
                g = int(max(0, min(255, y_ - 0.344  * (cb - 128) - 0.714 * (cr - 128))))
                b = int(max(0, min(255, y_ + 1.772  * (cb - 128))))
                palette[idx] = (r, g, b, a)

        # ── ODS (0x15): 비트맵 ────────────────────────
        elif seg_type == 0x15:
            if len(payload) < 7:
                continue
            o_id = struct.unpack('>H', payload[0:2])[0]
            seq  = payload[3]
            if seq & 0x80:   # first fragment
                if len(payload) < 11:
                    continue
                obj_w    = struct.unpack('>H', payload[7:9])[0]
                obj_h    = struct.unpack('>H', payload[9:11])[0]
                obj_data = payload[11:]
                obj_id   = o_id
            else:            # continuation fragment
                if o_id == obj_id:
                    obj_data += payload[4:]

        # ── END (0x80): DS 완료 → 저장 ───────────────
        elif seg_type == 0x80:
            display_sets.append({
                'pts'      : cur_pts,
                'is_empty' : is_empty_pcs,
                'palette'  : dict(palette),
                'obj_data' : obj_data,
                'obj_w'    : obj_w,
                'obj_h'    : obj_h,
            })
            # DS 경계마다 팔레트/오브젝트 초기화
            palette  = {}
            obj_data = b''
            obj_w    = obj_h = 0
            obj_id   = -1
            is_empty_pcs = False

    # ── DS 목록 → (start_ms, end_ms, image) 쌍으로 변환 ──
    #
    # PGS 이벤트 흐름:
    #   DS[i]  is_empty=False  → 자막 표시 시작 (start = pts)
    #   DS[i+1] is_empty=True  → 자막 지우기    (end   = pts)
    #
    # 단, 빈 DS가 없거나 다음 표시 DS가 바로 이어지는 경우도 있으므로
    # "다음 non-empty DS의 pts - 1ms"를 fallback end로 사용.
    # ────────────────────────────────────────────────────

    entries = []
    total   = len(display_sets)

    for i, ds in enumerate(display_sets):
        if ds['is_empty']:
            continue  # end marker — 아래서 처리됨

        start_ms = ds['pts']

        # end_ms 탐색: 바로 다음 DS가 empty면 그게 진짜 end
        end_ms = None
        if i + 1 < total:
            next_ds = display_sets[i + 1]
            if next_ds['is_empty']:
                end_ms = next_ds['pts']
            else:
                # 빈 DS 없이 다음 자막이 바로 시작되는 경우
                end_ms = next_ds['pts'] - 1
        if end_ms is None or end_ms <= start_ms:
            end_ms = start_ms + 3000  # 마지막 자막 fallback

        # 비트맵 복원
        if ds['obj_w'] == 0 or ds['obj_h'] == 0 or not ds['obj_data']:
            continue

        try:
            img = _decode_pgs_image(ds)
        except Exception:
            continue

        if img is None:
            continue

        entries.append({
            'start_ms' : start_ms,
            'end_ms'   : end_ms,
            'image'    : img,
        })

    return entries


def _decode_pgs_image(ds):
    """DS dict → RGBA PIL Image (PGS RLE 디코딩)"""
    obj_w   = ds['obj_w']
    obj_h   = ds['obj_h']
    palette = ds['palette']
    rle     = ds['obj_data']

    img = Image.new('RGBA', (obj_w, obj_h), (0, 0, 0, 0))
    pix = img.load()
    ri  = 0
    x, y = 0, 0

    while ri < len(rle) and y < obj_h:
        b1 = rle[ri]; ri += 1
        if b1 != 0x00:
            color = palette.get(b1, (255, 255, 255, 255))
            if x < obj_w:
                pix[x, y] = color
            x += 1
        else:
            if ri >= len(rle):
                break
            b2 = rle[ri]; ri += 1
            if b2 == 0x00:
                x = 0; y += 1
            elif b2 & 0xC0 == 0x00:
                x += b2
            elif b2 & 0xC0 == 0x40:
                if ri >= len(rle):
                    break
                x += ((b2 & 0x3F) << 8) | rle[ri]; ri += 1
            elif b2 & 0xC0 == 0x80:
                if ri >= len(rle):
                    break
                count = b2 & 0x3F
                cc    = rle[ri]; ri += 1
                color = palette.get(cc, (255, 255, 255, 255))
                for _ in range(count):
                    if x < obj_w:
                        pix[x, y] = color
                    x += 1
            else:
                if ri + 1 >= len(rle):
                    break
                b3 = rle[ri]; ri += 1
                cc = rle[ri]; ri += 1
                count = ((b2 & 0x3F) << 8) | b3
                color = palette.get(cc, (255, 255, 255, 255))
                for _ in range(count):
                    if x < obj_w:
                        pix[x, y] = color
                    x += 1

    return img


# ──────────────────────────────────────────────
# OCR — GLM-OCR 버전 (Tesseract 대체)
# ──────────────────────────────────────────────

def ocr_image(img, lang=None):
    """PIL Image → 텍스트 (GLM-OCR 공식 추론 방식)"""
    # 검정 배경에 자막 합성 후 RGB 변환
    bg = Image.new('RGB', img.size, (0, 0, 0))
    if img.mode == 'RGBA':
        bg.paste(img, mask=img.split()[3])
    else:
        bg.paste(img)

    # 3배 확대 → 작은 자막 글자 인식률 향상
    big = bg.resize((bg.width * 3, bg.height * 3), Image.LANCZOS)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": big},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }
    ]

    inputs = _processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(_model.device)
    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        generated_ids = _model.generate(**inputs, max_new_tokens=256)

    output_text = _processor.decode(
        generated_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return output_text.strip()


# ──────────────────────────────────────────────
# ASS 출력
# ──────────────────────────────────────────────

ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,40,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,10,10,20,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

def ms_to_ass(ms):
    cs = ms // 10
    s, cs = divmod(cs, 100)
    m, s  = divmod(s, 60)
    h, m  = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def write_ass(events, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(ASS_HEADER)
        for ev in events:
            text = ev['text'].replace('\n', '\\N')
            f.write(
                f"Dialogue: 0,{ms_to_ass(ev['start'])},{ms_to_ass(ev['end'])},"
                f"Default,,0,0,0,,{text}\n"
            )


# ──────────────────────────────────────────────
# 메인 변환 함수
# ──────────────────────────────────────────────

def convert(input_path, out_path, lang=None):
    input_path = Path(input_path)
    suffix     = input_path.suffix.lower()

    if not input_path.exists():
        print(f"[ERROR] 파일 없음: {input_path}"); sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # ── PGS (.sup) 경로 ──────────────────────────
    if suffix == '.sup':
        print(f"[1/3] PGS 파싱 중...  {input_path.name}")
        entries = parse_sup(input_path)
        print(f"      자막 {len(entries)}개 추출됨")

        print(f"[2/3] OCR 진행 중...  (GLM-OCR / {gpu_name})")
        events = []
        total  = len(entries)

        for i, entry in enumerate(entries):
            try:
                text = ocr_image(entry['image'], lang=lang)
                if not text:
                    continue
                events.append({
                    'start' : entry['start_ms'],
                    'end'   : entry['end_ms'],
                    'text'  : text,
                })
                preview = text.replace('\n', ' ')[:60]
                print(f"      [{i+1:>4}/{total}] {ms_to_ass(entry['start_ms'])} → {ms_to_ass(entry['end_ms'])}  {preview!r}")
            except Exception as e:
                print(f"      [{i+1:>4}/{total}] 건너뜀 ({e})")

        print(f"\n[3/3] ASS 파일 저장: {out_path}")
        write_ass(events, out_path)
        print(f"      완료!  총 {len(events)}/{total}개 자막 변환됨")

    # ── VobSub (.sub + .idx) 경로 ────────────────
    elif suffix == '.sub':
        idx_path = input_path.with_suffix('.idx')
        if not idx_path.exists():
            print(f"[ERROR] .idx 파일 없음: {idx_path}"); sys.exit(1)

        print(f"[1/4] IDX 파싱 중...  {idx_path.name}")
        palette, size, entries = parse_idx(idx_path)
        print(f"      팔레트 {len(palette)}색 | 해상도 {size[0]}x{size[1]} | 자막 {len(entries)}개")

        print(f"[2/4] SUB 로드 중...  {input_path.name}")
        with open(input_path, 'rb') as f:
            sub_data = f.read()
        print(f"      파일 크기: {len(sub_data) / 1024:.1f} KB")

        print(f"[3/4] OCR 진행 중...  (GLM-OCR / {gpu_name})")
        events = []
        total  = len(entries)

        for i, entry in enumerate(entries):
            start_ms = entry['time_ms']
            end_ms   = entries[i + 1]['time_ms'] if i + 1 < total else start_ms + 3000

            try:
                spu = read_sub_packet(sub_data, entry['offset'])
                if not spu: continue

                img = spu_to_image(spu, palette)
                if not img: continue

                text = ocr_image(img, lang=lang)
                if not text: continue

                events.append({'start': start_ms, 'end': end_ms, 'text': text})
                preview = text.replace('\n', ' ')[:60]
                print(f"      [{i+1:>4}/{total}] {ms_to_ass(start_ms)} → {ms_to_ass(end_ms)}  {preview!r}")
            except Exception as e:
                print(f"      [{i+1:>4}/{total}] 건너뜀 ({e})")

        print(f"\n[4/4] ASS 파일 저장: {out_path}")
        write_ass(events, out_path)
        print(f"      완료!  총 {len(events)}/{total}개 자막 변환됨")

    else:
        print(f"[ERROR] 지원하지 않는 형식: {suffix}  (.sup 또는 .sub만 가능)")
        sys.exit(1)


# ──────────────────────────────────────────────
# CLI 진입점
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='VobSub (.sub+.idx) / PGS (.sup) → GLM-OCR → ASS 변환기',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  python3 sub2ass.py movie.sup               # PGS (Blu-ray)
  python3 sub2ass.py movie.sub               # VobSub
  python3 sub2ass.py movie.sup -o output.ass

필요한 패키지 설치:
  pip install pillow transformers torch torchvision accelerate
  hf download zai-org/GLM-OCR
        """
    )
    parser.add_argument('input',          help='.sup 또는 .sub 파일 경로')
    parser.add_argument('-o', '--output', help='출력 .ass 경로 (기본: 입력파일명.ass)')
    parser.add_argument('--lang',         default=None, help='(레거시 옵션, GLM-OCR은 언어 자동 감지)')
    args = parser.parse_args()

    out = args.output or str(Path(args.input).with_suffix('.ass'))
    convert(args.input, out, lang=args.lang)


if __name__ == '__main__':
    main()
