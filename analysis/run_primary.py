from pathlib import Path
from features import Data
from selection import Config, Experiment
from evaluation import run

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    data = Data.load(here.parent)
    print(run(Experiment(data, here / 'results_v1/full', Config())))
