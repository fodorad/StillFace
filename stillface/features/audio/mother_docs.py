"""Hungarian documentation shipped inside the mother prosody package.

Every column of every table gets a description here; the package's ``dictionary.csv`` and
``docs/features.md`` are generated from the columns actually written, so an undocumented
column fails the build instead of shipping.
"""

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from stillface.features.io import write_atomic

DESCRIPTORS: dict[str, tuple[str, str]] = {
    "Loudness": ("észlelt hangosság (hallásmodell szerint súlyozott intenzitás)", "relatív"),
    "alphaRatio": ("energiaarány: 50-1000 Hz és 1-5 kHz között", "dB"),
    "hammarbergIndex": ("a 0-2 kHz és a 2-5 kHz sáv csúcsenergiájának aránya", "dB"),
    "slope0-500": ("a spektrum meredeksége 0-500 Hz között", "dB/Hz"),
    "slope500-1500": ("a spektrum meredeksége 500-1500 Hz között", "dB/Hz"),
    "spectralFlux": ("a spektrum változása az előző kerethez képest", "relatív"),
    "mfcc1": ("1. mel-kepsztrális együttható (spektrális burkoló)", "-"),
    "mfcc2": ("2. mel-kepsztrális együttható", "-"),
    "mfcc3": ("3. mel-kepsztrális együttható", "-"),
    "mfcc4": ("4. mel-kepsztrális együttható", "-"),
    "F0semitoneFrom27.5Hz": ("alaphang (F0) félhangban, 27,5 Hz-től mérve (openSMILE)", "félhang"),
    "jitterLocal": ("jitter: a periódushossz ciklusonkénti ingadozása", "arány"),
    "shimmerLocaldB": ("shimmer: az amplitúdó ciklusonkénti ingadozása", "dB"),
    "HNRdBACF": ("harmonikus-zaj arány (autokorrelációból)", "dB"),
    "logRelF0-H1-H2": ("az 1. és 2. felharmonikus energiakülönbsége (hangszínezet)", "dB"),
    "logRelF0-H1-A3": ("az 1. felharmonikus és a 3. formáns energiakülönbsége", "dB"),
    **{
        f"F{n}{key}": (f"{n}. formáns {what}", unit)
        for n in (1, 2, 3)
        for key, what, unit in (
            ("frequency", "középfrekvenciája", "Hz"),
            ("bandwidth", "sávszélessége", "Hz"),
            ("amplitudeLogRelF0", "energiája az F0-csúcshoz képest", "dB"),
        )
    },
}
"""eGeMAPS descriptor -> (meaning, unit). Reference: Eyben et al. 2016."""

FUNCTIONAL_STATS: dict[str, str] = {
    "amean": "átlag",
    "stddevNorm": "szórás / átlag (relatív változékonyság)",
    "percentile20.0": "20. percentilis",
    "percentile50.0": "medián",
    "percentile80.0": "80. percentilis",
    "pctlrange0-2": "terjedelem a 20. és 80. percentilis között",
    "meanRisingSlope": "az emelkedő szakaszok átlagos meredeksége",
    "stddevRisingSlope": "az emelkedő szakaszok meredekségének szórása",
    "meanFallingSlope": "az eső szakaszok átlagos meredeksége",
    "stddevFallingSlope": "az eső szakaszok meredekségének szórása",
}
"""eGeMAPS functional suffix -> meaning."""

TEMPORAL: dict[str, tuple[str, str]] = {
    "loudnessPeaksPerSec": (
        "hangossági csúcsok száma másodpercenként (szótagtempó-közelítés)",
        "1/s",
    ),
    "VoicedSegmentsPerSec": ("zöngés szakaszok száma másodpercenként", "1/s"),
    "MeanVoicedSegmentLengthSec": ("zöngés szakaszok átlagos hossza", "s"),
    "StddevVoicedSegmentLengthSec": ("zöngés szakaszok hosszának szórása", "s"),
    "MeanUnvoicedSegmentLength": ("zöngétlen szakaszok átlagos hossza", "s"),
    "StddevUnvoicedSegmentLength": ("zöngétlen szakaszok hosszának szórása", "s"),
    "equivalentSoundLevel_dBp": (
        "ekvivalens hangszint az egész megnyilatkozásra",
        "dB (nem kalibrált)",
    ),
}
"""eGeMAPS temporal and level functionals."""

POOLED_STATS: dict[str, str] = {
    "mean": "átlag",
    "std": "szórás",
    "p20": "20. percentilis",
    "p50": "medián",
    "p80": "80. percentilis",
}
"""Pooled statistic -> meaning."""

SUBSETS: dict[str, str] = {
    "all": "a megnyilatkozások minden keretén",
    "voiced": "a zöngés kereteken",
    "unvoiced": "a zöngétlen kereteken",
}
"""Pooling subset -> meaning."""

COLUMNS: dict[str, tuple[str, str, str]] = {
    "session": ("azonosító", "-", "ülésazonosító (ugyanaz, mint a többi StillFace táblában)"),
    "phase": ("azonosító", "-", "kísérleti fázis: play vagy reunion"),
    "phases": ("azonosító", "-", "az összevont fázisok"),
    "time_s": ("idő", "s", "a keret közepe, a fázis elejétől"),
    "mother": (
        "maszk (becslés)",
        "0/1",
        "anyai hang: női hang, amely hasonlít az anya hangmintájára",
    ),
    "baby": ("maszk (becslés)", "0/1", "baba hangja (VTC KCHI/OCH)"),
    "other": ("maszk (becslés)", "0/1", "más felnőtt: férfi, más nő vagy bizonytalan női hang"),
    "uncertain_female": ("maszk (becslés)", "0/1", "bizonytalan női hang (az 'other' része)"),
    "gong": ("maszk (becslés)", "0/1", "fázisjelző gong"),
    "speech": ("maszk (becslés)", "0/1", "Silero beszéddetektor: valószínűség >= 0,5"),
    "mother_clean": ("maszk", "0/1", "mother és nincs baby, other, gong"),
    "similarity": (
        "minőség",
        "0..1",
        "a szakasz beszélő-hasonlósága az anya mintájához (küszöb 0,35)",
    ),
    "similarity_median": ("minőség", "0..1", "a beszélő-hasonlóság mediánja"),
    "voiced": ("maszk", "0/1", "zöngés keret (az openSMILE talált alaphangot)"),
    "utterance": ("azonosító", "-", "megnyilatkozás sorszáma a fázisban; kereteknél -1 = nincs"),
    "praat_f0_hz": ("Praat jel, 10 ms", "Hz", "alaphang, 100-700 Hz tartomány; üres = zöngétlen"),
    "praat_intensity_db": ("Praat jel, 10 ms", "dB (nem kalibrált)", "intenzitás"),
    "praat_hnr_db": ("Praat jel, 10 ms", "dB", "harmonikus-zaj arány"),
    "start_s": ("idő", "s", "a megnyilatkozás eleje a fázison belül"),
    "end_s": ("idő", "s", "a megnyilatkozás vége a fázison belül"),
    "dur_s": ("időzítés", "s", "a megnyilatkozás hossza"),
    "voiced_s": ("időzítés", "s", "zöngés hang hossza"),
    "praat_f0_median_hz": (
        "összesített Praat",
        "Hz",
        "Praat F0 mediánja a megnyilatkozás-keretek közül azokon, ahol az openSMILE is zöngés",
    ),
    "f0_disagreement_st": (
        "minőség",
        "félhang",
        "Praat és openSMILE F0-medián eltérése; > 2 gyanús",
    ),
    "phase_s": ("időzítés", "s", "a feldolgozott hang hossza"),
    "mother_s": ("időzítés", "s", "anyai maszk hossza"),
    "mother_clean_s": ("időzítés", "s", "tiszta anyai maszk hossza"),
    "baby_overlap_s": ("időzítés", "s", "anya és baba egyszerre"),
    "speech_s": ("időzítés", "s", "megnyilatkozások összhossza"),
    "n_utterances": ("időzítés", "db", "megnyilatkozások száma"),
    "utterances_per_min": ("időzítés", "1/perc", "megnyilatkozás per perc"),
    "utterance_dur_mean_s": ("időzítés", "s", "átlagos megnyilatkozás-hossz"),
    "pause_median_s": ("időzítés", "s", "két megnyilatkozás közti idő mediánja (fázison belül)"),
    "voiced_fraction": ("időzítés", "0..1", "zöngés keretek aránya a megnyilatkozásokban"),
    "praat_f0_range_st": (
        "összesített Praat",
        "félhang",
        "F0 terjedelem: 90. és 10. percentilis aránya",
    ),
    "praat_intensity_db_median": ("összesített Praat", "dB (nem kalibrált)", "intenzitás mediánja"),
    "praat_hnr_db_median": ("összesített Praat", "dB", "HNR mediánja a zöngés kereteken"),
}
"""Column -> (level, unit, description) of everything that is not an eGeMAPS name."""

FILES: dict[str, tuple[str, str]] = {
    "frames": ("frames/<session>.csv.gz", "10 ms-os jelek és maszkok, sessionönként egy fájl"),
    "utterances.csv": ("tables/utterances.csv", "megnyilatkozásonként egy sor, eGeMAPS 88"),
    "phase_functionals.csv": (
        "tables/phase_functionals.csv",
        "session x fázis, összesített statisztikák",
    ),
    "session_functionals.csv": (
        "tables/session_functionals.csv",
        "sessionönként egy sor (play + reunion)",
    ),
}
"""Table key -> (path inside the package, what one file holds)."""


def _descriptor(name: str) -> tuple[str, str, str]:
    """``(descriptor, unit, meaning)`` of an openSMILE descriptor name."""
    base = name.split("_sma3")[0]
    base = "Loudness" if base == "loudness" else base
    voicing = ""
    for tag, text in (("UV", " (csak zöngétlen kereteken)"), ("V", " (csak zöngés kereteken)")):
        stripped = base.replace(tag, "", 1)
        if tag in base and stripped in DESCRIPTORS:
            base, voicing = stripped, text
            break
    meaning, unit = DESCRIPTORS[base]
    return base, unit, meaning + voicing


def describe(table: str, column: str) -> tuple[str, str, str]:
    """Level, unit and description of a column.

    Args:
        table: Key of :data:`FILES`.
        column: Column name.

    Returns:
        ``(level, unit, description)``.

    Raises:
        KeyError: If the column is unknown.
    """
    if column in COLUMNS:
        return COLUMNS[column]
    if column in TEMPORAL:
        meaning, unit = TEMPORAL[column]
        return ("eGeMAPS 88 funkcionál", unit, meaning)
    if table == "frames":
        _, unit, meaning = _descriptor(column)
        return ("eGeMAPS LLD, 10 ms", unit, meaning)
    if table == "utterances.csv":
        name, _, stat = column.rpartition("_")
        _, unit, meaning = _descriptor(name)
        if stat == "stddevNorm":
            unit = "-"
        elif stat.endswith("Slope"):
            unit = f"{unit}/s"
        return ("eGeMAPS 88 funkcionál", unit, f"{FUNCTIONAL_STATS[stat]}: {meaning}")
    name, subset, stat = column.rsplit(".", 2)
    _, unit, meaning = _descriptor(name)
    return (
        "összesített LLD-statisztika (nem eGeMAPS 88)",
        unit,
        f"{POOLED_STATS[stat]} {SUBSETS[subset]}: {meaning}",
    )


README = """# Anyai prozódia (StillFace)

{sessions} session, **play** és **reunion** fázis; ebből {speaking} sessionben van anyai
megnyilatkozás. A többiben nem volt elég tiszta női beszéd az anya hangmintájához, ott a sorok
üresek. Hang és átirat nincs a csomagban.

## Mi hol van

| Fájl | Egy sor | Mi van benne |
|---|---|---|
| [tables/session_functionals.csv](tables/session_functionals.csv) | session | play+reunion |
| [tables/phase_functionals.csv](tables/phase_functionals.csv) | session x fázis | fázisonként |
| [tables/utterances.csv](tables/utterances.csv) | megnyilatkozás | a hivatalos eGeMAPS 88 |
| [frames/](frames/) `<session>.csv.gz` | 10 ms | 25 LLD, Praat jelek, anya/baba/egyéb maszkok |
| [dictionary.csv](dictionary.csv) | oszlop | minden oszlop jelentése, szintje, egysége, fájlja |
| [docs/features.md](docs/features.md) | - | ugyanez olvasható formában |

## Három szint, ne keverd

1. **LLD (low-level descriptor)**: 25 jellemző 10 ms-onként, a teljes fázisra (nem csak az anyára).
   Anyai elemzéshez szűrj: `utterance >= 0` (a megnyilatkozások, a rövid belső szünetekkel együtt,
   amelyek kívül eshetnek az anyai maszkon) vagy szigorúbban `mother_clean == 1`.
2. **eGeMAPS 88 funkcionál**: az openSMILE szabványos összesítése, **megnyilatkozásonként**, a
   megnyilatkozás saját hangján. Csak ez nevezhető eGeMAPS 88-nak.
3. **Összesített LLD-statisztika**: átlag, szórás, percentilisek a fázis/session anyai kereteiből,
   `<LLD>.<részhalmaz>.<statisztika>` néven. Saját számítás, nem eGeMAPS 88.

Háttér: [Eyben et al. 2016 (GeMAPS)](https://doi.org/10.1109/TAFFC.2015.2457417),
[openSMILE](https://audeering.github.io/opensmile-python/),
[Praat/Parselmouth](https://parselmouth.readthedocs.io).

## Hogyan készült

1. Hang: 16 kHz mono, erősítés és normalizálás nélkül, fázisonként.
2. Ki beszél: [VTC 2](https://github.com/LAAC-LSCP/VTC) hangtípusok (gyerek, nő, férfi); a női
   szakaszok közül az anyáé az, amelyik [pyannote](https://github.com/pyannote/pyannote-audio)
   beszélő-lenyomat alapján hasonlít a hangmintájára. Beszéd/csend:
   [Silero VAD](https://github.com/snakers4/silero-vad).
3. LLD és eGeMAPS 88: openSMILE {opensmile} `eGeMAPSv02`; Praat (Parselmouth {parselmouth}):
   F0 100-700 Hz, intenzitás, HNR. VTC verzió: 2.2.

Az LLD-nevekben `sma3` = 3 keretes mozgóátlag, `nz` = csak zöngés kereten értelmezett. Zöngétlen
kereten minden `nz` oszlop üres (az openSMILE formáns-értékei ott nem értelmesek). A `time_s`
pontossága kb. 10 ms, mert az elemzőablakok 20 és 60 ms hosszúak.

## Szabályok

- **Anyai keret**: női hang, az anya hangmintájához hasonló; `mother_clean`: baba, más felnőtt és
  gong nélkül.
- **Megnyilatkozás**: tiszta anyai beszéd; legfeljebb 0,3 s szünet még benne marad, ha közben nincs
  más hang; 0,1 s-nál rövidebb nincs.
- **Üres cella = nem mérhető**, sosem 0. Hangfüggő jellemző (F0, jitter, shimmer, HNR, formánsok)
  csak zöngés kereten létezik. Megnyilatkozásnál legalább 0,2 s zöngés hang, összesítésnél
  legalább 0,5 s adat kell.

## Példa (Python)

```python
import pandas as pd

frames = pd.read_csv("frames/<session>.csv.gz")
mother = frames[frames.utterance >= 0]
utterances = pd.read_csv("tables/utterances.csv")
good = utterances[(utterances.voiced_s >= 0.2) & ~(utterances.f0_disagreement_st > 2)]
```

## Korlátok

- Az anya/baba/egyéb címkék **automatikus becslések**, kézi annotációval nincsenek ellenőrizve.
  Szigorításhoz használd a `similarity` oszlopot (küszöb 0,35) és az `f0_disagreement_st` jelzést.
  Ebben a csomagban a megnyilatkozások {over2} részénél 2, {over7} részénél 7 félhangnál nagyobb a
  Praat és az openSMILE F0 eltérése.
- Megnyilatkozásba csak a beszéddetektor által talált beszéd kerül. A kimaradt tiszta anyai
  keretek kb. 17%-a zöngés (halk hang, dúdolás, nevetés is lehet); ezek a `frames/` fájlokban
  megvannak (`mother_clean == 1` és `utterance == -1`).
- A korábbi StillFace audio-csomag F0 értékei eltérhetnek: ott a babával átfedő és a nem-beszéd
  keretek is számítottak. Tisztítva az F0 terjedelem jellemzően kb. 2,5 félhanggal szűkebb; a
  korábbi statisztikai teszteket ezen az adaton még nem futtattuk újra.
- Egyszerre beszélő hangokat nem választunk szét; az átfedést kihagyjuk, de a nem észlelt
  átfedés bent maradhat.
- Más női hang, amely az anyáéval egyszerre szól, nem különíthető el.
- A hangerő/intenzitás nem kalibrált, ülések között abszolút értékben nem hasonlítható össze.
- A halk hangot vagy dúdolást a beszéddetektor kihagyhatja.
- Az adatok személyes adatokból származnak, csak a kutatócsoporton belül kezelhetők.
{failed}"""
"""Template of the package README."""


def write_docs(
    out: Path,
    columns: Mapping[str, Sequence[str]],
    facts: Mapping[str, object],
    failed: Sequence[str],
) -> None:
    """Write ``README.md``, ``dictionary.csv`` and ``docs/features.md``.

    Args:
        out: Package folder.
        columns: Table key (see :data:`FILES`) mapped to its columns.
        facts: Values of the README placeholders.
        failed: Messages of the phases that are missing.
    """
    rows = [
        (FILES[table][0], column, *describe(table, column))
        for table, names in columns.items()
        for column in names
    ]
    missing = ""
    if failed:
        # Only the phase key: the messages may name local files.
        keys = ", ".join(f.split(":")[0] for f in failed)
        missing = f"\n## Hiányzó fázisok\n\nNincs feldolgozható hang (session/fázis): {keys}\n"

    def dictionary(tmp: Path) -> None:
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("file", "column", "level", "unit", "description"))
            writer.writerows(rows)

    sections = ["# Jellemzők", "[Vissza a leíráshoz](../README.md)"]
    for table, (path, what) in FILES.items():
        if table not in columns:
            continue
        lines = [
            f"## {path}",
            what,
            "",
            "| oszlop | szint | egység | jelentés |",
            "|---|---|---|---|",
        ]
        lines += [f"| `{c}` | {lv} | {u} | {d} |" for p, c, lv, u, d in rows if p == path]
        sections.append("\n".join(lines))
    features = "\n\n".join(sections) + "\n"
    readme = README.format(**facts, failed=missing)
    write_atomic(out / "dictionary.csv", dictionary)
    write_atomic(out / "docs" / "features.md", lambda t: t.write_text(features, encoding="utf-8"))
    write_atomic(out / "README.md", lambda t: t.write_text(readme, encoding="utf-8"))
