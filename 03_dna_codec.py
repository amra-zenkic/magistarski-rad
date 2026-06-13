# koristim onaj dna_codec a ne ovaj
import numpy as np
import random
import math
from typing import List, Tuple

OLIGO_LENGTH   = 200
PAYLOAD_BASES  = 166   # 166 baza korisnog sadržaja
INDEX_BASES    = 14    # 14 baza za seed indeks (2^28 = dovoljno)
BITS_PER_BASE  = 2
PAYLOAD_BITS   = PAYLOAD_BASES * BITS_PER_BASE  # = 332 bita

# Rotaciono mapiranje: svaka baza ovisi o prethodnoj
# rot[prev][bits] → nova baza (izbjegava homopolymere, balansira GC)
ROTATION = {
    'A': {'00': 'C', '01': 'G', '10': 'T', '11': 'A'},
    'C': {'00': 'G', '01': 'T', '10': 'A', '11': 'C'},
    'G': {'00': 'T', '01': 'A', '10': 'C', '11': 'G'},
    'T': {'00': 'A', '01': 'C', '10': 'G', '11': 'T'},
}
ROTATION_INV = {
    'A': {'C': '00', 'G': '01', 'T': '10', 'A': '11'},
    'C': {'G': '00', 'T': '01', 'A': '10', 'C': '11'},
    'G': {'T': '00', 'A': '01', 'C': '10', 'G': '11'},
    'T': {'A': '00', 'C': '01', 'G': '10', 'T': '11'},
}

def bits_to_dna_rotation(bits: str, first_base: str = 'A') -> str:
    """Rotaciono kodiranje — nema homopolymera, GC ~50%."""
    assert len(bits) % 2 == 0
    dna = []
    prev = first_base
    for i in range(0, len(bits), 2):
        base = ROTATION[prev][bits[i:i+2]]
        dna.append(base)
        prev = base
    return ''.join(dna)

def dna_to_bits_rotation(dna: str, first_base: str = 'A') -> str:
    bits = []
    prev = first_base
    for base in dna:
        bits.append(ROTATION_INV[prev][base])
        prev = base
    return ''.join(bits)

def bytes_to_bits(data: bytes) -> str:
    return ''.join(f'{byte:08b}' for byte in data)

def bits_to_bytes(bits: str) -> bytes:
    assert len(bits) % 8 == 0
    return bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))

def int_to_dna_index(seed: int, length: int = INDEX_BASES) -> str:
    """Konvertuj seed u DNA indeks fiksne duljine."""
    bits = f'{seed:0{length * 2}b}'
    return bits_to_dna_rotation(bits)

def dna_index_to_int(dna: str) -> int:
    bits = dna_to_bits_rotation(dna)
    return int(bits, 2)

def get_degree(num_chunks: int, seed: int) -> int:
    rng = random.Random(seed)
    R = max(1, int(num_chunks / (5 * math.log(max(num_chunks / 0.05, 1.01)))))
    probs = []
    total = 0
    for d in range(1, num_chunks + 1):
        p = (1.0 / num_chunks) if d == 1 else (1.0 / (d * (d - 1)))
        if d <= R:
            p += R / (d * num_chunks)
        elif d == R + 1:
            p += R * math.log(R / 0.05) / num_chunks
        probs.append(p)
        total += p
    probs = [p / total for p in probs]
    r = rng.random()
    cumulative = 0
    for d, p in enumerate(probs, 1):
        cumulative += p
        if r <= cumulative:
            return d
    return num_chunks

def get_source_blocks(degree: int, num_chunks: int, seed: int) -> List[int]:
    rng = random.Random(seed + 1)
    return rng.sample(range(num_chunks), min(degree, num_chunks))

def encode_to_dna(data: bytes, redundancy: float = 1.5) -> Tuple[List[str], int]:
    bits = bytes_to_bits(data)
    if len(bits) % PAYLOAD_BITS != 0:
        bits += '0' * (PAYLOAD_BITS - len(bits) % PAYLOAD_BITS)
    
    chunks = [bits[i:i+PAYLOAD_BITS] for i in range(0, len(bits), PAYLOAD_BITS)]
    num_chunks = len(chunks)
    target_oligos = int(num_chunks * redundancy)
    
    oligos = []
    for seed in range(target_oligos * 3):
        if len(oligos) >= target_oligos:
            break
        degree = get_degree(num_chunks, seed)
        source_blocks = get_source_blocks(degree, num_chunks, seed)
        
        payload_bits = chunks[source_blocks[0]]
        for idx in source_blocks[1:]:
            payload_bits = ''.join(str(int(a) ^ int(b)) for a, b in zip(payload_bits, chunks[idx]))
        
        index_dna = int_to_dna_index(seed)
        payload_dna = bits_to_dna_rotation(payload_bits)
        oligo = index_dna + payload_dna
        oligos.append(oligo)
    
    print(f"  Enkodiran: {num_chunks} chunkova → {len(oligos)} oligo-a ({len(oligos)/num_chunks:.2f}x redundancija)")
    return oligos, num_chunks

def decode_from_dna(oligos: List[str], num_chunks: int) -> bytes:
    equations = []
    for oligo in oligos:
        index_dna = oligo[:INDEX_BASES]
        payload_dna = oligo[INDEX_BASES:]
        seed = dna_index_to_int(index_dna)
        payload_bits = dna_to_bits_rotation(payload_dna)
        degree = get_degree(num_chunks, seed)
        source_blocks = get_source_blocks(degree, num_chunks, seed)
        equations.append([set(source_blocks), payload_bits])
    
    decoded = {}
    changed = True
    while changed and len(decoded) < num_chunks:
        changed = False
        for eq in equations:
            blocks, payload = eq
            # Oduzmi poznate
            for b in list(blocks):
                if b in decoded:
                    payload = ''.join(str(int(a) ^ int(c)) for a, c in zip(payload, decoded[b]))
                    blocks.remove(b)
                    eq[1] = payload
                    changed = True
            if len(blocks) == 1:
                idx = next(iter(blocks))
                if idx not in decoded:
                    decoded[idx] = payload
                    changed = True
    
    if len(decoded) < num_chunks:
        print(f"  UPOZORENJE: Dekodiran {len(decoded)}/{num_chunks} chunkova!")
    
    all_bits = ''.join(decoded.get(i, '0' * PAYLOAD_BITS) for i in range(num_chunks))
    trim = len(all_bits) - (len(all_bits) % 8)
    return bits_to_bytes(all_bits[:trim])

if __name__ == "__main__":
    print("=== Test DNA Fountain kodeka ===\n")
    test_data = b"Hello, DNA Storage! " * 50
    print(f"Originalni podaci: {len(test_data)} bytes")
    
    print("\n[Enkodiranje]")
    oligos, num_chunks = encode_to_dna(test_data, redundancy=1.5)
    print(f"Generirani oligo-i: {len(oligos)}")
    print(f"Primjer oligo ({len(oligos[0])} baza): {oligos[0]}")
    gc = (oligos[0].count('G') + oligos[0].count('C')) / len(oligos[0])
    print(f"GC sadržaj prvog: {gc:.2%}")
    
    print("\n[Dekodiranje]")
    recovered = decode_from_dna(oligos, num_chunks)
    match = test_data == recovered[:len(test_data)]
    print(f"Rekonstrukcija uspješna: {match}")
    if not match:
        print(f"  Originalno: {test_data[:50]}")
        print(f"  Recovered:  {recovered[:50]}")