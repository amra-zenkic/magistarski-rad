"""
dna_codec.py

Simulacijski DNA Fountain kodek za potrebe magistarskog rada.

Ovaj modul implementira end-to-end dio koji pretvara binarne podatke
u DNA oligo-sekvence i zatim pokušava rekonstruisati originalni bitstream.

Namjena modula:
    - koristiti se u 04_dna_error_simulation.py
    - analizirati otpornost DNA-storage sistema na greške
    - omogućiti jasnu statistiku uspjeha/neuspjeha dekodiranja

Glavne karakteristike:
    1. Podaci se dijele na izvorne blokove fiksne veličine.
    2. Svaki DNA oligo predstavlja jedan Fountain droplet.
    3. Droplet se dobija XOR kombinovanjem izabranih izvornih blokova.
    4. Seed određuje stepen dropleta i izbor izvornih blokova.
    5. CRC-16 se koristi za detekciju korumpiranih oligo-sekvenci.
    6. Korumpirani oligo se odbacuje i tretira kao erasure.
    7. Rekonstrukcija je uspješna samo ako su svi izvorni blokovi dekodirani.
    8. SHA-256 hash provjerava da je rekonstruisani bitstream identičan originalu.

Važna metodološka napomena:
    Ovaj modul predstavlja simulacijsku implementaciju DNA Fountain principa.
    Uključeni su osnovni DNA filteri, GC sadržaj i homopolymer ograničenje,
    ali se ne modeliraju svi laboratorijski aspekti sinteze, amplifikacije
    i sekvenciranja DNA.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any


# ============================================================
# 1. Osnovni parametri DNA oligo strukture
# ============================================================

# Ukupna dužina jednog oliga u bazama.
# Svaka baza nosi 2 bita u ovom pojednostavljenom mapiranju:
#   A, T, C, G  <=>  00, 01, 10, 11
OLIGO_BASES = 180

# Seed identifikuje droplet.
# Dekoder iz seeda deterministički rekonstruiše:
#   - degree dropleta
#   - indekse izvornih blokova koji su XOR-ovani
INDEX_BITS = 32
INDEX_BYTES = INDEX_BITS // 8

# CRC-16 služi za detekciju korumpiranih oligo-sekvenci.
# 16 bita odgovara 8 DNA baza.
CHECKSUM_BITS = 16
CHECKSUM_BYTES = CHECKSUM_BITS // 8

# Ukupan broj bita po oligu:
#   180 baza * 2 bita = 360 bita = 45 bajtova
TOTAL_BITS = OLIGO_BASES * 2
TOTAL_BYTES = TOTAL_BITS // 8

# Payload je dio oliga koji nosi XOR-ovani sadržaj izvornih blokova.
# Za 180 baza:
#   payload = 360 - 32 - 16 = 312 bita = 39 bajtova
PAYLOAD_BITS = TOTAL_BITS - INDEX_BITS - CHECKSUM_BITS
PAYLOAD_BYTES = PAYLOAD_BITS // 8

WHITENING_SEED = 20240614

assert TOTAL_BITS % 8 == 0, "Ukupan broj bita mora biti djeljiv sa 8."
assert INDEX_BITS % 8 == 0, "INDEX_BITS mora biti djeljiv sa 8."
assert CHECKSUM_BITS % 8 == 0, "CHECKSUM_BITS mora biti djeljiv sa 8."
assert PAYLOAD_BITS % 8 == 0, "PAYLOAD_BITS mora biti djeljiv sa 8."
assert INDEX_BYTES + PAYLOAD_BYTES + CHECKSUM_BYTES == TOTAL_BYTES


# ============================================================
# 2. Mapiranje binarnih podataka u DNA alfabet
# ============================================================

BITS_TO_BASE = {
    "00": "A",
    "01": "T",
    "10": "C",
    "11": "G",
}

BASE_TO_BITS = {
    "A": "00",
    "T": "01",
    "C": "10",
    "G": "11",
}

NUCLEOTIDES = ("A", "T", "C", "G")


def bytes_to_dna(data: bytes) -> str:
    """
    Pretvara bajtove u DNA sekvencu koristeći 2-bitno mapiranje.

    Jedan bajt ima 8 bita, pa se mapira u 4 DNA baze.

    Primjer:
        11001001 -> 11 00 10 01 -> G A C T
    """
    bits = "".join(f"{byte:08b}" for byte in data)
    return "".join(
        BITS_TO_BASE[bits[i:i + 2]]
        for i in range(0, len(bits), 2)
    )


def dna_to_bytes(dna: str) -> bytes:
    """
    Pretvara DNA sekvencu nazad u bajtove.

    Funkcija je stroga:
        - ako se pojavi baza van {A, T, C, G}, baca ValueError
        - dužina DNA sekvence mora biti djeljiva sa 4 baze,
          jer 4 baze nose 8 bita, odnosno 1 bajt
    """
    if any(base not in BASE_TO_BITS for base in dna):
        raise ValueError("DNA sekvenca sadrži nedozvoljene baze.")

    if len(dna) % 4 != 0:
        raise ValueError("Dužina DNA sekvence mora biti djeljiva sa 4.")

    bits = "".join(BASE_TO_BITS[base] for base in dna)

    return bytes(
        int(bits[i:i + 8], 2)
        for i in range(0, len(bits), 8)
    )


# Stare pomoćne funkcije ostavljene su radi lakšeg testiranja i čitljivosti.
# Glavni kodek ispod radi direktno sa bajtovima jer je to efikasnije
# i jasnije za realni bitstream.
def bytes_to_bits(data: bytes) -> str:
    return "".join(f"{byte:08b}" for byte in data)


def bits_to_bytes(bits: str) -> bytes:
    bits = bits[:len(bits) - len(bits) % 8]
    return bytes(
        int(bits[i:i + 8], 2)
        for i in range(0, len(bits), 8)
    )


def bits_to_dna(bits: str) -> str:
    if len(bits) % 2 != 0:
        raise ValueError("Broj bitova mora biti paran za 2-bitno DNA mapiranje.")

    return "".join(
        BITS_TO_BASE[bits[i:i + 2]]
        for i in range(0, len(bits), 2)
    )


def dna_to_bits(dna: str) -> str:
    if any(base not in BASE_TO_BITS for base in dna):
        raise ValueError("DNA sekvenca sadrži nedozvoljene baze.")

    return "".join(BASE_TO_BITS[base] for base in dna)


# ============================================================
# 3. Konfiguracija DNA Fountain sistema
# ============================================================

@dataclass(frozen=True)
class DNACodecConfig:
    """
    Parametri DNA Fountain kodeka.

    gc_min i gc_max:
        Dozvoljeni raspon GC sadržaja.
        GC sadržaj je procenat baza G i C u oligo sekvenci.

    max_homopolymer:
        Maksimalna dozvoljena dužina ponavljanja iste baze.
        Npr. AAAA je homopolymer dužine 4.

    soliton_c i soliton_delta:
        Parametri robust soliton distribucije za LT/Fountain kodiranje.

    max_attempt_factor:
        Pošto dio kandidata može biti odbačen zbog GC/homopolymer filtera,
        encoder pokušava generisati više kandidata nego što mu je potrebno.
    """
    oligo_bases: int = OLIGO_BASES
    index_bits: int = INDEX_BITS
    checksum_bits: int = CHECKSUM_BITS
    payload_bits: int = PAYLOAD_BITS
    payload_bytes: int = PAYLOAD_BYTES

    gc_min: float = 0.45
    gc_max: float = 0.55
    max_homopolymer: int = 3

    enforce_dna_constraints: bool = True

    soliton_c: float = 0.1
    soliton_delta: float = 0.05

    max_attempt_factor: int = 80


DEFAULT_CONFIG = DNACodecConfig()


@dataclass
class DNAEncodingMetadata:
    """
    Metadata potrebna za dekodiranje DNA Fountain zapisa.

    U stvarnom storage sistemu ova metadata bi morala biti pohranjena
    zajedno sa podacima ili kodirana u posebnom zaglavlju.

    U ovom radu metadata ostaje u simulacijskom sistemu i koristi se
    za provjeru ispravnosti rekonstrukcije.
    """
    original_data_len: int
    original_sha256: str

    num_chunks: int
    payload_bytes: int
    padding_bytes: int

    redundancy: float
    target_oligos: int
    generated_oligos: int
    attempted_seeds: int

    rejected_gc: int
    rejected_homopolymer: int
    rejected_other: int
    attempted_degree_counts: dict[str, int]
    accepted_degree_counts: dict[str, int]

    oligo_bases: int = OLIGO_BASES
    index_bits: int = INDEX_BITS
    checksum_bits: int = CHECKSUM_BITS
    payload_bits: int = PAYLOAD_BITS

    gc_min: float = DEFAULT_CONFIG.gc_min
    gc_max: float = DEFAULT_CONFIG.gc_max
    max_homopolymer: int = DEFAULT_CONFIG.max_homopolymer
    whitening_seed: int = WHITENING_SEED
    soliton_c: float = DEFAULT_CONFIG.soliton_c
    soliton_delta: float = DEFAULT_CONFIG.soliton_delta

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        """
        JSON reprezentacija metapodataka.
        Korisno ako želiš metadata snimiti u fajl.
        """
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_json(text: str) -> "DNAEncodingMetadata":
        return DNAEncodingMetadata(**json.loads(text))


@dataclass
class DNADecodeStats:
    """
    Statistika procesa dekodiranja.
    Ove vrijednosti su korisne za 04_dna_error_simulation.py i za rezultate rada.
    """
    total_oligos: int
    valid_oligos: int

    discarded_length: int
    discarded_invalid_base: int
    discarded_checksum: int

    decoded_chunks: int
    num_chunks: int
    iterations: int

    success_before_hash: bool
    hash_ok: bool

    recovered_bytes: int
    expected_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DNADecodeResult:
    """
    Rezultat dekodiranja.

    success:
        True samo ako su ispunjena oba uslova:
            1. svi izvorni chunkovi su rekonstruisani
            2. SHA-256 hash rekonstruisanog bitstreama odgovara originalu

    data:
        Rekonstruisani bajtovi ako je rekonstrukcija uspjela.
        Ako rekonstrukcija nije uspjela, data je None.

    stats:
        Detaljna statistika dekodiranja.
    """
    success: bool
    data: bytes | None
    stats: DNADecodeStats


# ============================================================
# 4. CRC-16 checksum
# ============================================================

def crc16_ccitt(data: bytes, initial: int = 0xFFFF) -> int:
    """
    Računa CRC-16/CCITT-FALSE checksum.

    Parametri:
        polynomial = 0x1021
        initial    = 0xFFFF
        xorout     = 0x0000

    CRC se koristi za detekciju korumpiranih oligo-sekvenci.
    U ovom sistemu CRC ne ispravlja grešku, nego omogućava da se
    korumpirani oligo odbaci prije Fountain dekodiranja.

    Vjerovatnoća slučajnog prolaska pogrešne sekvence kroz 16-bitni CRC
    približno je 1 / 2^16.
    """
    crc = initial

    for byte in data:
        crc ^= byte << 8

        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF

    return crc & 0xFFFF


def checksum16(data: bytes) -> bytes:
    """
    Vraća CRC-16 kao 2 bajta u big-endian formatu.
    """
    return crc16_ccitt(data).to_bytes(CHECKSUM_BYTES, byteorder="big")



# ============================================================
# 5. DNA validacija: GC sadržaj i homopolymeri
# ============================================================

def gc_content(oligo: str) -> float:
    """
    Računa GC sadržaj oligo-sekvence.

    GC sadržaj = broj G i C baza / ukupna dužina sekvence.
    """
    return (oligo.count("G") + oligo.count("C")) / len(oligo)


def max_homopolymer_run(oligo: str) -> int:
    """
    Vraća maksimalnu dužinu uzastopnog ponavljanja iste baze.

    Primjer:
        ATCCCGTA -> maksimalni homopolymer je CCC, dužina 3.
    """
    if not oligo:
        return 0

    max_run = 1
    current_run = 1

    for i in range(1, len(oligo)):
        if oligo[i] == oligo[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1

    return max_run


def validate_oligo(
    oligo: str,
    config: DNACodecConfig = DEFAULT_CONFIG
) -> tuple[bool, str | None]:
    """
    Provjerava da li oligo zadovoljava osnovna DNA ograničenja.

    Vraća:
        (True, None) ako je oligo validan
        (False, razlog) ako nije validan

    Razlozi:
        - length
        - invalid_base
        - gc
        - homopolymer
    """
    if len(oligo) != config.oligo_bases:
        return False, "length"

    if any(base not in NUCLEOTIDES for base in oligo):
        return False, "invalid_base"

    gc = gc_content(oligo)
    if not (config.gc_min <= gc <= config.gc_max):
        return False, "gc"

    if max_homopolymer_run(oligo) > config.max_homopolymer:
        return False, "homopolymer"

    return True, None


# ============================================================
# 6. Robust soliton distribucija i izbor blokova
# ============================================================

@lru_cache(maxsize=None)
def robust_soliton_distribution(
    num_chunks: int,
    c: float = DEFAULT_CONFIG.soliton_c,
    delta: float = DEFAULT_CONFIG.soliton_delta
) -> tuple[float, ...]:
    """
    Računa robust soliton distribuciju za LT/Fountain kodiranje.

    LT kodovi generišu droplete različitog stepena.
    Stepen označava koliko izvornih blokova učestvuje u jednom dropletu.

    Robust soliton distribucija povećava vjerovatnoću da tokom peeling
    dekodiranja postoji dovoljan broj degree-1 jednačina, što je ključno
    za uspješnu rekonstrukciju.

    Funkcija vraća tuple dužine num_chunks, gdje element i odgovara
    vjerovatnoći stepena d = i + 1.
    """
    if num_chunks <= 0:
        raise ValueError("num_chunks mora biti pozitivan.")

    if num_chunks == 1:
        return (1.0,)

    # Ideal soliton dio.
    rho = [0.0] * (num_chunks + 1)
    rho[1] = 1.0 / num_chunks

    for d in range(2, num_chunks + 1):
        rho[d] = 1.0 / (d * (d - 1))

    # Robust dodatak.
    R = c * math.log(num_chunks / delta) * math.sqrt(num_chunks)

    if R <= 0:
        M = num_chunks
    else:
        M = int(math.floor(num_chunks / R))
        M = max(1, min(M, num_chunks))

    tau = [0.0] * (num_chunks + 1)

    for d in range(1, M):
        tau[d] = R / (d * num_chunks)

    # Za d = M koristi se posebna vrijednost.
    tau[M] = R * math.log(max(R / delta, 1.000001)) / num_chunks

    # Normalizacija.
    Z = sum(rho[1:]) + sum(tau[1:])

    distribution = [
        (rho[d] + tau[d]) / Z
        for d in range(1, num_chunks + 1)
    ]

    return tuple(distribution)


def get_degree(
    num_chunks: int,
    seed: int,
    config: DNACodecConfig = DEFAULT_CONFIG
) -> int:
    """
    Deterministički bira stepen dropleta na osnovu seeda.

    Isti seed i isti num_chunks uvijek daju isti degree.
    To je neophodno jer dekoder mora rekonstruisati strukturu dropleta
    samo iz seeda pohranjenog u oligu.
    """
    distribution = robust_soliton_distribution(
        num_chunks,
        config.soliton_c,
        config.soliton_delta,
    )

    rng = random.Random(seed)
    r = rng.random()

    cumulative = 0.0

    for degree, probability in enumerate(distribution, start=1):
        cumulative += probability

        if r <= cumulative:
            return degree

    return num_chunks


def get_source_blocks(
    degree: int,
    num_chunks: int,
    seed: int
) -> list[int]:
    """
    Deterministički bira izvorne blokove koji učestvuju u dropletu.

    Koristimo seed + 1 da izbor blokova ne koristi isti tok slučajnosti
    kao izbor degree vrijednosti.
    """
    rng = random.Random(seed + 1)
    degree = min(degree, num_chunks)

    return rng.sample(range(num_chunks), degree)


# ============================================================
# 7. Pomoćne funkcije za XOR i droplete
# ============================================================

def xor_bytes(a: bytes, b: bytes) -> bytes:
    """
    XOR dva bajtovska niza jednake dužine.
    """
    if len(a) != len(b):
        raise ValueError("XOR zahtijeva bajtovske nizove jednake dužine.")

    return bytes(x ^ y for x, y in zip(a, b))

# ============================================================
# 5. Whitening / scrambling binarnog frame-a
# ============================================================


@lru_cache(maxsize=None)
def whitening_mask(length: int, seed: int = WHITENING_SEED) -> bytes:
    """
    Generiše determinističku pseudonasumičnu masku za whitening.

    Zašto je ovo potrebno?

    Bez whitening-a, seed dio frame-a za male seed vrijednosti sadrži mnogo
    nula. Pošto mapiranje 00 -> A, početak oliga bi često imao dugačke
    homopolimere, npr. AAAAAAAAAA, pa bi svi takvi oligi pali na DNA filteru.

    Whitening rješava taj problem tako što binarni frame prije DNA mapiranja
    XOR-uje sa fiksnom pseudonasumičnom maskom.

    Važno:
        Whitening nije enkripcija.
        Maska je fiksna i deterministička.
        Dekoder koristi istu masku da vrati originalni frame.
    """
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(length))


def whiten_frame(frame: bytes) -> bytes:
    """
    Primjenjuje whitening nad binarnim frame-om.

    Pošto je XOR simetričan, ista funkcija se koristi i za de-whitening:

        original = whiten_frame(whiten_frame(original))
    """
    mask = whitening_mask(len(frame))
    return xor_bytes(frame, mask)


def xor_many(blocks: list[bytes]) -> bytes:
    """
    XOR više blokova jednake dužine.
    """
    if not blocks:
        raise ValueError("Lista blokova za XOR ne smije biti prazna.")

    result = blocks[0]

    for block in blocks[1:]:
        result = xor_bytes(result, block)

    return result


def build_droplet_frame(
    seed: int,
    chunks: list[bytes],
    config: DNACodecConfig = DEFAULT_CONFIG
) -> bytes:
    """
    Formira binarni frame jednog dropleta.

    Logička struktura prije whitening-a:

        [ seed | payload | CRC-16 ]

    gdje je:
        seed    = 4 bajta
        payload = 39 bajtova za OLIGO_BASES=180
        CRC-16  = 2 bajta

    Ukupno:
        4 + 39 + 2 = 45 bajtova

    Nakon toga se cijeli frame deterministički whiten-uje prije mapiranja
    u DNA. Whitening smanjuje pojavu dugih homopolimera i poboljšava GC balans.

    Dekoder prvo radi de-whitening, a zatim provjerava CRC.
    """
    if seed < 0 or seed >= 2 ** INDEX_BITS:
        raise ValueError("Seed ne može stati u 32 bita.")

    num_chunks = len(chunks)
    degree = get_degree(num_chunks, seed, config)
    source_indices = get_source_blocks(degree, num_chunks, seed)

    selected_chunks = [chunks[i] for i in source_indices]
    payload = xor_many(selected_chunks)

    seed_bytes = seed.to_bytes(INDEX_BYTES, byteorder="big")
    crc = checksum16(seed_bytes + payload)

    plain_frame = seed_bytes + payload + crc

    if len(plain_frame) != TOTAL_BYTES:
        raise RuntimeError(
            f"Neispravna dužina frame-a: {len(plain_frame)} bajtova, "
            f"očekivano {TOTAL_BYTES}."
        )

    # Whitening prije DNA mapiranja.
    encoded_frame = whiten_frame(plain_frame)

    return encoded_frame

def parse_droplet_frame(frame: bytes) -> tuple[int, bytes, bytes]:
    """
    Rastavlja frame na seed, payload i primljeni CRC.

    Vraća:
        seed, payload, received_crc
    """
    if len(frame) != TOTAL_BYTES:
        raise ValueError("Frame ima neispravnu dužinu.")

    seed_bytes = frame[:INDEX_BYTES]
    payload_start = INDEX_BYTES
    payload_end = INDEX_BYTES + PAYLOAD_BYTES

    payload = frame[payload_start:payload_end]
    received_crc = frame[payload_end:payload_end + CHECKSUM_BYTES]

    seed = int.from_bytes(seed_bytes, byteorder="big")

    return seed, payload, received_crc


# ============================================================
# 8. Enkodiranje bajtova u DNA oligo-sekvence
# ============================================================

def encode_to_dna(
    data: bytes,
    redundancy: float = 3.0,
    config: DNACodecConfig = DEFAULT_CONFIG,
    verbose: bool = True,
) -> tuple[list[str], DNAEncodingMetadata]:
    """
    Enkodira binarne podatke u DNA oligo-sekvence.

    Parametri:
        data:
            Bajtovi koji se žele pohraniti.
            U tvom radu ovo će biti komprimirani bitstream slike.

        redundancy:
            Koliko oliga generisati u odnosu na broj izvornih chunkova.
            Primjer:
                redundancy = 3.0 znači približno 3K oliga za K chunkova.

        config:
            Parametri DNA kodeka.

        verbose:
            Da li ispisivati sažetak.

    Vraća:
        oligos:
            Lista DNA oligo-sekvenci.

        metadata:
            Metadata potrebna za dekodiranje i validaciju.

    Metodološki važno:
        Encoder može odbaciti neke candidate olige zbog GC sadržaja
        ili homopolymer ograničenja. Zato se broj pokušaja može razlikovati
        od broja konačno prihvaćenih oliga.
    """
    if not data:
        raise ValueError("Data ne smije biti prazan bajtovski niz.")

    if redundancy < 1.0:
        raise ValueError("Redundancy mora biti >= 1.0.")

    original_data_len = len(data)
    original_sha256 = hashlib.sha256(data).hexdigest()

    # Podaci se dijele na blokove od PAYLOAD_BYTES bajtova.
    # Ako posljednji blok nije pun, dodaje se zero padding.
    padding_bytes = (-len(data)) % config.payload_bytes
    padded_data = data + (b"\x00" * padding_bytes)

    chunks = [
        padded_data[i:i + config.payload_bytes]
        for i in range(0, len(padded_data), config.payload_bytes)
    ]

    num_chunks = len(chunks)
    target_oligos = math.ceil(num_chunks * redundancy)

    oligos: list[str] = []

    rejected_gc = 0
    rejected_homopolymer = 0
    rejected_other = 0
    attempted_degree_counts: dict[str, int] = {}
    accepted_degree_counts: dict[str, int] = {}

    max_attempts = max(
        target_oligos,
        target_oligos * config.max_attempt_factor,
    )

    seed = 0
    attempts = 0

    while len(oligos) < target_oligos and attempts < max_attempts:
        degree_key = str(get_degree(num_chunks, seed, config))
        attempted_degree_counts[degree_key] = (
            attempted_degree_counts.get(degree_key, 0) + 1
        )
        frame = build_droplet_frame(seed, chunks, config)
        oligo = bytes_to_dna(frame)

        attempts += 1

        if config.enforce_dna_constraints:
            is_valid, reason = validate_oligo(oligo, config)

            if not is_valid:
                if reason == "gc":
                    rejected_gc += 1
                elif reason == "homopolymer":
                    rejected_homopolymer += 1
                else:
                    rejected_other += 1

                seed += 1
                continue

        oligos.append(oligo)
        accepted_degree_counts[degree_key] = accepted_degree_counts.get(degree_key, 0) + 1
        seed += 1

    if len(oligos) < target_oligos:
        raise RuntimeError(
            "Nije moguće generisati dovoljan broj validnih oliga. "
            f"Traženo: {target_oligos}, generisano: {len(oligos)}, "
            f"pokušaja: {attempts}. "
            "Povećaj max_attempt_factor ili ublaži GC/homopolymer ograničenja."
        )

    metadata = DNAEncodingMetadata(
        original_data_len=original_data_len,
        original_sha256=original_sha256,

        num_chunks=num_chunks,
        payload_bytes=config.payload_bytes,
        padding_bytes=padding_bytes,

        redundancy=redundancy,
        target_oligos=target_oligos,
        generated_oligos=len(oligos),
        attempted_seeds=attempts,

        rejected_gc=rejected_gc,
        rejected_homopolymer=rejected_homopolymer,
        rejected_other=rejected_other,
        attempted_degree_counts=attempted_degree_counts,
        accepted_degree_counts=accepted_degree_counts,

        oligo_bases=config.oligo_bases,
        index_bits=config.index_bits,
        checksum_bits=config.checksum_bits,
        payload_bits=config.payload_bits,

        gc_min=config.gc_min,
        gc_max=config.gc_max,
        max_homopolymer=config.max_homopolymer,
        whitening_seed=WHITENING_SEED,
        soliton_c=config.soliton_c,
        soliton_delta=config.soliton_delta,
    )

    if verbose:
        print(
            "  Enkodiranje završeno: "
            f"{original_data_len} B → {num_chunks} chunkova → "
            f"{len(oligos)} oliga ({len(oligos) / num_chunks:.2f}x)"
        )
        print(
            "  DNA filteri: "
            f"odbijeno GC={rejected_gc}, "
            f"homopolymer={rejected_homopolymer}, "
            f"ostalo={rejected_other}, "
            f"pokušaja={attempts}"
        )

    return oligos, metadata


# ============================================================
# 9. Dekodiranje DNA oligo-sekvenci u bajtove
# ============================================================

def decode_from_dna(
    oligos: list[str],
    metadata: DNAEncodingMetadata,
    config: DNACodecConfig = DEFAULT_CONFIG,
    verbose: bool = True,
) -> DNADecodeResult:
    """
    Dekodira DNA oligo-sekvence nazad u originalne bajtove.

    Koraci:
        1. Svaki oligo se pretvara u binarni frame.
        2. Provjerava se dužina i validnost baza.
        3. Provjerava se CRC-16.
        4. Nevalidni oligi se odbacuju.
        5. Iz validnih oliga se formiraju LT/Fountain jednačine.
        6. Peeling dekoder pokušava rekonstruisati sve izvorne chunkove.
        7. Ako su svi chunkovi rekonstruisani, uklanja se padding.
        8. SHA-256 provjerava identičnost originalnog i rekonstruisanog bitstreama.

    Važno:
        Funkcija ne popunjava nedostajuće chunkove nulama.
        Ako makar jedan chunk nije rekonstruisan, success=False.
    """
    equations: list[list[Any]] = []

    discarded_length = 0
    discarded_invalid_base = 0
    discarded_checksum = 0
    valid_oligos = 0

    for oligo in oligos:
        # Dužina mora biti tačno OLIGO_BASES.
        if len(oligo) != config.oligo_bases:
            discarded_length += 1
            continue

        if any(base not in NUCLEOTIDES for base in oligo):
            discarded_invalid_base += 1
            continue

        try:
            # Oligo se prvo vraća u whiten-ovani binarni frame.
            encoded_frame = dna_to_bytes(oligo)

            # Zatim se primjenjuje isti XOR whitening da dobijemo originalni frame:
            # [seed | payload | CRC-16]
            frame = whiten_frame(encoded_frame)

        except ValueError:
            discarded_invalid_base += 1
            continue

        if len(frame) != TOTAL_BYTES:
            discarded_length += 1
            continue

        seed, payload, received_crc = parse_droplet_frame(frame)
        seed_bytes = seed.to_bytes(INDEX_BYTES, byteorder="big")
        expected_crc = checksum16(seed_bytes + payload)

        if received_crc != expected_crc:
            discarded_checksum += 1
            continue

        degree = get_degree(metadata.num_chunks, seed, config)
        source_indices = get_source_blocks(degree, metadata.num_chunks, seed)

        # Jednačina ima:
        #   - skup nepoznatih blokova
        #   - payload koji je XOR tih blokova
        equations.append([set(source_indices), payload])
        valid_oligos += 1

    decoded: dict[int, bytes] = {}

    changed = True
    iterations = 0

    while changed and len(decoded) < metadata.num_chunks:
        changed = False
        iterations += 1

        for equation in equations:
            source_blocks, payload = equation

            # Uklanjamo već dekodirane blokove iz jednačine.
            for block_index in list(source_blocks):
                if block_index in decoded:
                    payload = xor_bytes(payload, decoded[block_index])
                    source_blocks.remove(block_index)
                    equation[1] = payload
                    changed = True

            # Ako je ostao tačno jedan nepoznat blok, možemo ga dekodirati.
            if len(source_blocks) == 1:
                block_index = next(iter(source_blocks))

                if block_index not in decoded:
                    decoded[block_index] = payload
                    changed = True

    success_before_hash = len(decoded) == metadata.num_chunks

    recovered_data: bytes | None = None
    recovered_sha256 = ""
    hash_ok = False
    recovered_bytes = 0

    if success_before_hash:
        # Svi blokovi moraju postojati. Ne koristimo default vrijednosti.
        padded_recovered = b"".join(
            decoded[i]
            for i in range(metadata.num_chunks)
        )

        recovered_data = padded_recovered[:metadata.original_data_len]
        recovered_bytes = len(recovered_data)

        recovered_sha256 = hashlib.sha256(recovered_data).hexdigest()
        hash_ok = recovered_sha256 == metadata.original_sha256

        if not hash_ok:
            # Ako hash nije dobar, tretiramo rekonstrukciju kao neuspješnu.
            recovered_data = None

    stats = DNADecodeStats(
        total_oligos=len(oligos),
        valid_oligos=valid_oligos,

        discarded_length=discarded_length,
        discarded_invalid_base=discarded_invalid_base,
        discarded_checksum=discarded_checksum,

        decoded_chunks=len(decoded),
        num_chunks=metadata.num_chunks,
        iterations=iterations,

        success_before_hash=success_before_hash,
        hash_ok=hash_ok,

        recovered_bytes=recovered_bytes,
        expected_bytes=metadata.original_data_len,
    )

    success = success_before_hash and hash_ok

    if verbose:
        print(
            "  Dekoder: "
            f"validnih={valid_oligos}, "
            f"odbačeno_crc={discarded_checksum}, "
            f"odbačeno_dužina={discarded_length}, "
            f"odbačeno_baze={discarded_invalid_base}, "
            f"dekodirano={len(decoded)}/{metadata.num_chunks}, "
            f"hash_ok={hash_ok}"
        )

        if not success:
            print("  UPOZORENJE: Rekonstrukcija nije uspješna.")

    return DNADecodeResult(
        success=success,
        data=recovered_data,
        stats=stats,
    )


# ============================================================
# 10. Teorijska pomoćna funkcija za analizu grešaka
# ============================================================

def theoretical_oligo_survival_probability(
    sub_rate: float,
    oligo_bases: int = OLIGO_BASES
) -> float:
    """
    Procjenjuje vjerovatnoću da oligo ne sadrži nijednu supstituciju.

    Ako je sub_rate vjerovatnoća supstitucije po bazi, a oligo ima L baza,
    vjerovatnoća da nijedna baza nije promijenjena je:

        P(valid bez greške) = (1 - sub_rate)^L

    Ovo je korisno za objašnjenje zašto sistem ima prag:
        - dok ostaje dovoljno validnih oliga, Fountain dekoder radi
        - kada ih nema dovoljno, rekonstrukcija naglo prestaje biti moguća
    """
    if not (0.0 <= sub_rate <= 1.0):
        raise ValueError("sub_rate mora biti u intervalu [0, 1].")

    return (1.0 - sub_rate) ** oligo_bases


# ============================================================
# 11. Samostalni test modula
# ============================================================

if __name__ == "__main__":
    print("=== Test DNA Fountain kodeka sa CRC-16, whitening-om i DNA filterima ===\n")

    test_data = b"Hello, DNA Storage! " * 100

    print(f"Originalni podaci: {len(test_data)} bajtova")
    print(f"Oligo dužina: {OLIGO_BASES} baza")
    print(f"Payload: {PAYLOAD_BITS} bita = {PAYLOAD_BYTES} bajtova po dropletu")
    print(f"Seed: {INDEX_BITS} bita")
    print(f"Checksum: {CHECKSUM_BITS} bita")
    print(f"Whitening seed: {WHITENING_SEED}\n")

    oligos, metadata = encode_to_dna(
        test_data,
        redundancy=3.0,
        verbose=True,
    )

    print("\nPrimjer prva 3 oliga:")
    for i, oligo in enumerate(oligos[:3], start=1):
        print(
            f"  Oligo {i}: "
            f"GC={gc_content(oligo):.3f}, "
            f"max_homopolymer={max_homopolymer_run(oligo)}, "
            f"seq={oligo[:60]}..."
        )

    result = decode_from_dna(
        oligos,
        metadata,
        verbose=True,
    )

    print("\n=== Rezultat testa ===")
    print(f"Rekonstrukcija uspješna: {result.success}")

    if result.success:
        print(f"Podaci identični originalu: {result.data == test_data}")

    print("\nMetadata:")
    print(metadata.to_json())

    print("\nDecode stats:")
    print(json.dumps(result.stats.to_dict(), indent=2))
