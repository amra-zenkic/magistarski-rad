# 03_dna_codec.py isto kao on samo sto se dna_codec koristi u 04 fajlu
import random
import math
import hashlib
from typing import List, Tuple

OLIGO_BASES   = 180
CHECKSUM_BITS = 16                              # CRC u zadnjih 8 baza
INDEX_BITS    = 32                              # seed u prvih 16 baza
PAYLOAD_BITS  = (OLIGO_BASES * 2) - INDEX_BITS - CHECKSUM_BITS  # = 272 bita

BITS_TO_BASE = {'00': 'A', '01': 'T', '10': 'C', '11': 'G'}
BASE_TO_BITS = {'A': '00', 'T': '01', 'C': '10', 'G': '11'}
NUCLEOTIDES  = list('ATCG')

def bits_to_dna(bits: str) -> str:
    assert len(bits) % 2 == 0
    return ''.join(BITS_TO_BASE[bits[i:i+2]] for i in range(0, len(bits), 2))

def dna_to_bits(dna: str) -> str:
    return ''.join(BASE_TO_BITS[b] for b in dna if b in BASE_TO_BITS)

def bytes_to_bits(data: bytes) -> str:
    return ''.join(f'{b:08b}' for b in data)

def bits_to_bytes(bits: str) -> bytes:
    bits = bits[:len(bits) - len(bits) % 8]
    return bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))

def checksum16(bits: str) -> str:
    """16-bitni checksum od payload+index bitova."""
    val = int(hashlib.md5(bits.encode()).hexdigest(), 16) & 0xFFFF
    return f'{val:016b}'

def get_degree(num_chunks: int, seed: int) -> int:
    rng = random.Random(seed)
    R = max(1, int(num_chunks / (5 * math.log(max(num_chunks / 0.05, 1.01)))))
    probs, total = [], 0
    for d in range(1, num_chunks + 1):
        p = (1.0 / num_chunks) if d == 1 else (1.0 / (d * (d - 1)))
        if d <= R:   p += R / (d * num_chunks)
        elif d == R+1: p += R * math.log(R / 0.05) / num_chunks
        probs.append(p); total += p
    probs = [p / total for p in probs]
    r, cumulative = rng.random(), 0
    for d, p in enumerate(probs, 1):
        cumulative += p
        if r <= cumulative: return d
    return num_chunks

def get_source_blocks(degree: int, num_chunks: int, seed: int) -> List[int]:
    rng = random.Random(seed + 1)
    return rng.sample(range(num_chunks), min(degree, num_chunks))

def encode_to_dna(data: bytes, redundancy: float = 2.0) -> Tuple[List[str], int]:
    bits = bytes_to_bits(data)
    pad = (-len(bits)) % PAYLOAD_BITS
    bits += '0' * pad
    chunks = [bits[i:i+PAYLOAD_BITS] for i in range(0, len(bits), PAYLOAD_BITS)]
    num_chunks = len(chunks)
    target = int(num_chunks * redundancy)

    oligos = []
    for seed in range(target * 2):
        if len(oligos) >= target: break
        degree = get_degree(num_chunks, seed)
        src = get_source_blocks(degree, num_chunks, seed)
        payload = chunks[src[0]]
        for idx in src[1:]:
            payload = ''.join(str(int(a) ^ int(b)) for a, b in zip(payload, chunks[idx]))
        index_bits = f'{seed:032b}'
        crc = checksum16(index_bits + payload)
        oligo = bits_to_dna(index_bits + payload + crc)
        oligos.append(oligo)

    print(f"  Enkodiran: {num_chunks} chunkova → {len(oligos)} oligo-a ({len(oligos)/num_chunks:.2f}x)")
    return oligos, num_chunks

def decode_from_dna(oligos: List[str], num_chunks: int) -> bytes:
    equations = []
    total_bits = INDEX_BITS + PAYLOAD_BITS + CHECKSUM_BITS
    valid, discarded = 0, 0

    for oligo in oligos:
        bits = dna_to_bits(oligo)
        if len(bits) < total_bits:
            discarded += 1; continue

        index_bits = bits[:INDEX_BITS]
        payload    = bits[INDEX_BITS:INDEX_BITS + PAYLOAD_BITS]
        recv_crc   = bits[INDEX_BITS + PAYLOAD_BITS:total_bits]
        exp_crc    = checksum16(index_bits + payload)

        if recv_crc != exp_crc:
            discarded += 1; continue  # koruptiran → odbaci

        seed = int(index_bits, 2)
        degree = get_degree(num_chunks, seed)
        src = get_source_blocks(degree, num_chunks, seed)
        equations.append([set(src), payload])
        valid += 1

    print(f"  Dekoder: {valid} validnih, {discarded} odbačenih oligo-a")

    decoded, changed = {}, True
    while changed and len(decoded) < num_chunks:
        changed = False
        for eq in equations:
            blocks, payload = eq
            for b in list(blocks):
                if b in decoded:
                    payload = ''.join(str(int(a) ^ int(c)) for a, c in zip(payload, decoded[b]))
                    blocks.discard(b)
                    eq[1] = payload
                    changed = True
            if len(blocks) == 1:
                idx = next(iter(blocks))
                if idx not in decoded:
                    decoded[idx] = payload
                    changed = True

    if len(decoded) < num_chunks:
        print(f"  UPOZORENJE: Dekodiran {len(decoded)}/{num_chunks} chunkova")

    all_bits = ''.join(decoded.get(i, '0' * PAYLOAD_BITS) for i in range(num_chunks))
    return bits_to_bytes(all_bits)


if __name__ == "__main__":
    print("=== Test DNA Fountain kodeka sa checksum filtrom ===\n")
    test_data = b"Hello, DNA Storage! " * 50
    print(f"Originalni podaci: {len(test_data)} bytes")
    oligos, num_chunks = encode_to_dna(test_data, redundancy=2.0)
    recovered = decode_from_dna(oligos, num_chunks)
    print(f"Rekonstrukcija uspješna: {test_data == recovered[:len(test_data)]}")