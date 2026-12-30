"""Full rebuild from original archive. Add --materialize to recreate full processed CSV."""
import argparse
from src.prepare import prepare
from src.model import train
from src.visualize import main as charts
from src.predict import replay_test
def main():
    p=argparse.ArgumentParser();p.add_argument('--materialize',action='store_true');a=p.parse_args()
    clean,q=prepare(a.materialize);train(clean);charts();print('Replayed',replay_test(clean),'held-out rows.')
if __name__=='__main__': main()
