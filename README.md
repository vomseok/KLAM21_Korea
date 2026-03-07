# KLAM21-K: Korean Cold Air Drainage Model

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-4.0.0-orange.svg)](CHANGELOG.md)
[![QGIS 3.16+](https://img.shields.io/badge/QGIS-3.16+-brightgreen.svg)](https://qgis.org/)

**?…ì¼ ê¸°ìƒì²?DWD) KLAM_21 ?‰ê¸°ë¥?ë°°ì¶œ ëª¨ë¸???œêµ­???ì‘ ë²„ì „**

KLAM21-K???…ì¼ KLAM_21(Kaltluft-Abfluss-Modell)???œêµ­??ëª¬ìˆœ ê¸°í›„ ì¡°ê±´??ë§ê²Œ ì¡°ì •???‰ê¸°ë¥??œë??ˆì´??ëª¨ë¸?…ë‹ˆ?? KMA/DWD 30??ê¸°í›„?‰ë…„ê°?1991-2020)??ê¸°ë°˜??ê³„ì ˆë³?ë³µì‚¬?‰ê° ì¡°ì •ê³„ìˆ˜ë¥??ìš©?˜ì—¬, ?œêµ­ ì¡°ê±´?ì„œ???¼ê°„ ?‰ê¸°ë¥˜ë? ?•ë??˜ê²Œ ëª¨ì˜?©ë‹ˆ??

## ì£¼ìš” ?¹ì§•

- **?¤ì¸¡ ê¸°ë°˜ ê³„ì ˆë³?ì¡°ì •**: KMA ASOS 119(?˜ì›)ê³?DWD 01420(?„ë‘?¬í‘¸ë¥´íŠ¸) 360ê°œì›” ?„ì „ ê¸°í›„?‰ë…„ê°’ìœ¼ë¡??„ì¶œ??Î±ê³„ìˆ˜
- **?˜ê²½ë¶€ ? ì??¼ë³µì§€???°ê³„**: ì¤‘ë¶„ë¥?22ê°???ª© ??KLAM21-K ? ì??´ìš© ?´ë˜???ë™ ë³€??- **?œêµ­ ?¹ìœ  ? ì??´ìš©**: ???´ìˆ˜ê¸?ë¹„ë‹´?˜ê¸°), ?„íŒŒ???¨ì? ??ê³ ìœ  ë§¤ê°œë³€???¬í•¨
- **QGIS ?ŒëŸ¬ê·¸ì¸**: GUI ê¸°ë°˜ ?œë??ˆì´???¤í–‰ ë°?ê²°ê³¼ ?œê°??
## ê³„ì ˆë³?ì¡°ì •ê³„ìˆ˜ (Î±)

| ê³„ì ˆ | Î± | Pmax (W/mÂ²) | ë¬¼ë¦¬???˜ë? |
|------|-----|-------------|-----------|
| ë´?(3-5?? | 1.00 | 30.0 | ?????™ë“± ì¡°ê±´ |
| ?¬ë¦„ (6-8?? | 0.73 | 21.9 | ëª¬ìˆœ ?µë„???˜í•œ ?‰ê° ?µì œ |
| ê°€??(9-11?? | 0.95 | 28.5 | ?”ì—¬ ?˜ì¦ê¸°ì— ?˜í•œ ?½í•œ ?µì œ |
| ê²¨ìš¸ (12-2?? | 1.08 | 32.4 | ?œë² ë¦¬ì•„ ê±´ì¡°???˜í•œ ?‰ê° ê°•í™” |

> Î± = L*_Korea / L*_Germany (???¥íŒŒë³µì‚¬ ?ì‹¤ ë¹„ìœ¨)
> Brunt (1932) ?? Îµa = 0.52 + 0.065?še

## ?¤ì¹˜

### Python ?¨í‚¤ì§€

```bash
git clone https://github.com/vomseok/KLAM21-K.git
cd KLAM21-K
pip install -e .
```

### QGIS ?ŒëŸ¬ê·¸ì¸

1. [Releases](https://github.com/vomseok/KLAM21-K/releases)?ì„œ ìµœì‹  ZIP ?¤ìš´ë¡œë“œ
2. QGIS ???ŒëŸ¬ê·¸ì¸ ??ZIP?ì„œ ?¤ì¹˜
3. QGIS ?¬ì‹œ??
## ë¹ ë¥¸ ?œì‘

```python
from klam21_korea.core import get_korean_params, map_landcover_to_klam
import numpy as np

# 1. ê³„ì ˆë³?ë§¤ê°œë³€???¤ì •
params = get_korean_params('summer')
print(f"?¬ë¦„ Î± = {params.alpha}, Pmax = {params.Pmax} W/mÂ²")
# ?¬ë¦„ Î± = 0.73, Pmax = 21.9 W/mÂ²

# 2. ? ì??¼ë³µì§€????KLAM ? ì??´ìš© ë³€??landcover = np.array([[210, 310], [110, 710]])  # ?? ?°ë¦¼, ì£¼ê±°, ?˜ì—­
klam_classes = map_landcover_to_klam(landcover, month=7)

# 3. ê³µê°„ ?´ì†?¤ë¥  ê³„ì‚°
from klam21_korea.core import get_heat_loss_array
P = get_heat_loss_array(klam_classes, Pmax=params.Pmax)
print(P)
# [[ 3.7 12.3]    ?????´ìˆ˜ê¸?: 0.17Ã—21.9, ?°ë¦¼: 0.56Ã—21.9
#  [ 6.1  0.0]]   ??ì£¼ê±°: 0.28Ã—21.9, ?˜ì—­: 0.00
```

## ?°ì´??ì¶œì²˜

| ?°ì´??| ì¶œì²˜ | ê¸°ê°„ | ?‘ê·¼ |
|--------|------|------|------|
| ?œêµ­ ê¸°ìƒ | KMA ASOS 119 (?˜ì›) | 1991-2020 | [data.kma.go.kr](https://data.kma.go.kr) |
| ?…ì¼ ê¸°ìƒ | DWD 01420 (Frankfurt, WMO 10637) | 1991-2020 | [opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/daily/kl/historical/) |
| ? ì??¼ë³µ | ?˜ê²½ë¶€ ? ì??¼ë³µì§€??(ì¤‘ë¶„ë¥? | - | [egis.me.go.kr](https://egis.me.go.kr) |
| MODIS LST | MOD11A2 v061 | 2019-2023 | [Google Earth Engine](https://earthengine.google.com) |

## ?„ë¡œ?íŠ¸ êµ¬ì¡°

```
KLAM21-K/
?œâ??€ klam21_korea/              # ë©”ì¸ ?¨í‚¤ì§€
??  ?œâ??€ core/                  # ?µì‹¬ ë¬¼ë¦¬ ëª¨ë“ˆ
??  ??  ?œâ??€ korean_adjustment.py   # ê³„ì ˆë³?Î±, ê¸°ìƒ ?°ì´????  ??  ?”â??€ landcover_mapping.py   # ? ì??¼ë³µ ?°ê³„????  ?”â??€ data/                  # ì°¸ì¡° ?°ì´???œâ??€ tests/                     # ê²€ì¦??ŒìŠ¤??(12ê°?
?œâ??€ examples/                  # ?¬ìš© ?ˆì œ
?œâ??€ docs/                      # ë¬¸ì„œ
?œâ??€ CHANGELOG.md
?œâ??€ LICENSE
?”â??€ README.md
```

## ê²€ì¦??ŒìŠ¤??
```bash
cd tests
python test_v4_verification.py
```

```
KLAM21-K v4.0.0 Verification Suite
??Î± values match manuscript Table 3
??Pmax values match manuscript Table 4
??Î± values independently verified from raw climate data
??Land cover mapping verified (21 subcategories)
...
Results: 12/12 passed ??ALL TESTS PASSED ??```

## ì°¸ê³ ë¬¸í—Œ

- Brunt, D. (1932). Notes on radiation in the atmosphere, I. *Q. J. R. Meteorol. Soc.*, 58, 389-418.
- Sievers, U. (2005). Das Kaltluft-Abfluss-Modell KLAM_21. *Berichte des DWD*, 227.
- Sievers, U. and Kossmann, M. (2016). The cold air drainage model KLAM_21. *Weather and Climate*, 36, 2-24.
- Kwon, Y. (2026). Parameter adjustment rationale for adapting KLAM_21 to Korean climate. *?œêµ­?€ê¸°í™˜ê²½í•™?Œì?* (submitted).

## ê¸°ì—¬ ë°©ë²•

[CONTRIBUTING.md](CONTRIBUTING.md) ì°¸ì¡°. PR ?˜ì˜?©ë‹ˆ??

## ?¼ì´? ìŠ¤

[MIT License](LICENSE) ???ìœ ë¡?²Œ ?¬ìš©, ?˜ì •, ë°°í¬ ê°€?¥í•©?ˆë‹¤.

## ?¸ìš©

```bibtex
@article{kwon2026klam21k,
  title={?‰ê¸°ë¥?ëª¨ë¸ KLAM\_21???œêµ­ ?ìš©???„í•œ ë§¤ê°œë³€??ì¡°ì • ê·¼ê±° ?œì•ˆ},
  author={Kwon, Yongseok},
  journal={?œêµ­?€ê¸°í™˜ê²½í•™?Œì?},
  year={2026},
  note={submitted}
}
```
