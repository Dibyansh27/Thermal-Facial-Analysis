"""Verify capture-to-Excel processing on synthetic 320 x 240 frames."""
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

stats = import_module('2_region_stats')
average = import_module('3_average')


def main():
    folder = Path('thermal_output/demo')
    folder.mkdir(parents=True, exist_ok=True)
    polygons = {
        'zone A': [[50, 60], [110, 60], [110, 120], [50, 120]],
        'zone B': [[210, 60], [270, 60], [270, 120], [210, 120]],
    }
    for i in range(3):
        frame = np.full((240, 320), 21.0)
        frame[50:140, 40:140] = 32.0 + 0.1*i
        frame[50:140, 180:280] = 33.0 + 0.1*i
        pd.DataFrame(frame).to_csv(folder / f'frame{i}_raw.csv', index=False)
        (folder / f'frame{i}_regions.json').write_text(json.dumps(polygons))
    stats.process_folder(str(folder))
    average.average_folder(str(folder))
    rows = pd.read_excel(folder / 'region_stats_ALL.xlsx')
    assert len(rows) == 6
    np.testing.assert_allclose(rows.groupby('region').mean_temp.mean(), [32.1, 33.1])
    assert (folder / 'region_AVERAGE.xlsx').exists()
    print('Verified two synthetic regions across three frames.')


if __name__ == '__main__':
    main()

