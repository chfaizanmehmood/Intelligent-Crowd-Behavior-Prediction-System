"""Puts the real training code into one Kaggle notebook, and the data into one zip. Run again after changing the code.

  python build_kaggle.py        -> kaggle_upload/icbps_crowd_data.zip and kaggle_upload/icbps_train.ipynb
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; M8 = ROOT / "backend-m8-convlstm"; OUT = ROOT / "kaggle_upload"
CODE = ["m8_convlstm/__init__.py", "m8_convlstm/model.py", "m8_convlstm/forecast.py", "m8_convlstm/behaviour.py", "scripts/behaviour_forecast.py", "scripts/simulated_training.py", "scripts/gpu_training.py"]


def cell(kind, text): return {"cell_type": kind, "metadata": {}, "source": text.splitlines(True), **({"outputs": [], "execution_count": None} if kind == "code" else {})}


def notebook():
    cells = [cell("markdown", "# ICBPS: comparing ConvLSTM sizes and memory\nReal people come from staged experiments and drills (Juelich Pedestrian Dynamics Data Archive, CC BY 4.0). Simulated people were made with JuPedSim.\n\n**Before you start:** right side, *Session options*, *Accelerator*: **GPU T4 x2**. Then *Run All*."),
             cell("code", "import torch\nassert torch.cuda.is_available(), 'The GPU is off. Right side: Session options, Accelerator, GPU T4 x2. Then Run All again.'\nprint(torch.cuda.get_device_name(0))")]
    cells.append(cell("code", "import os\nfor d in ('m8_convlstm', 'scripts'): os.makedirs('/kaggle/working/code/backend-m8-convlstm/' + d, exist_ok=True)"))
    for f in CODE: cells.append(cell("code", f"%%writefile /kaggle/working/code/backend-m8-convlstm/{f}\n" + ((M8 / f).read_text(encoding="utf-8") or "#\n")))
    cells.append(cell("code", "from pathlib import Path\nfound = [p.parent for p in Path('/kaggle/input').rglob('real.npz')]\nassert found, 'The data is not attached. Right side: Add Input, Your Datasets, icbps crowd data.'\nDATA = found[0]; print(DATA, [p.name for p in DATA.iterdir()])"))
    cells.append(cell("code", "!python /kaggle/working/code/backend-m8-convlstm/scripts/gpu_training.py --data \"{DATA}\" --out /kaggle/working/result"))
    cells.append(cell("code", "import shutil\nfor p in Path('/kaggle/working/result').glob('*.npy'): p.unlink()\nshutil.make_archive('/kaggle/working/icbps_result', 'zip', '/kaggle/working/result'); print('Download icbps_result.zip from the Output panel')"))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); text = json.dumps(notebook(), indent=1); (OUT / "icbps_train.ipynb").write_text(text, encoding="utf-8")
    with zipfile.ZipFile(OUT / "icbps_crowd_data.zip", "w", zipfile.ZIP_STORED) as z:
        z.write(ROOT / "data/juelich/behaviour7.npz", "real.npz"); z.write(ROOT / "data/simulated_behaviours/maps.npz", "simulated.npz")
        z.writestr("SOURCES.txt", (ROOT / "data/juelich/sets/SOURCES.txt").read_text(encoding="utf-8") + "\nAlso: crossing 10.34735/ped.2013.3, entrance 10.34735/ped.2018.1, oval 10.34735/ped.2021.5, school groups 10.34735/ped.2014.1, evacuation drills 10.34735/ped.2013.9\nsimulated.npz: made by us with JuPedSim, not real people\n")
    print(*(f"{p.name} {p.stat().st_size / 1e6:.0f} MB" for p in OUT.iterdir()), sep="\n")
