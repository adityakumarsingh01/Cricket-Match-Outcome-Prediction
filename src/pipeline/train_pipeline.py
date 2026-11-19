import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from train_pipeline import TrainPipeline

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
