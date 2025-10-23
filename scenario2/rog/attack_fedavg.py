import argparse
import torch
from main import main

def parse_args():
    parser = argparse.ArgumentParser(description="Script per eseguire FedAvg con argomenti")
    parser.add_argument('--seed', type=int, default=0, help='Seed per torch.manual_seed')
    parser.add_argument('--config', type=str, required=True, help='Percorso al file di configurazione YAML')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    torch.manual_seed(args.seed)
    main(args.config)