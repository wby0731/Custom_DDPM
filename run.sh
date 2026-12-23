#################################################
# Experiment on the EMNIST-MNIST dataset
#################################################
# uv run -m main -MC 64 -NS cos -D EMNIST-MNIST -NCM 1 2 2 -AR 2 4 -MC 64 train -TE 250 -TBS 128 -TLR 0.0001
# uv run -m main -MC 64 -NS cos -D EMNIST-MNIST -NCM 1 2 2 -AR 2 4 -MC 64 gen -TE 200 -TBS 128 -TLR 0.0001
uv run -m main -MC 64 -NS cos -D EMNIST-MNIST -NCM 1 2 2 -AR 2 4 -MC 64 -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 -TE 250 -BS 128 -LR 0.0001 --eval-model LeNet
# uv run -m main -MC 64 -NS cos -D EMNIST-MNIST -NCM 1 2 2 -AR 2 4 -MC 64 -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 -TE 250 -BS 128 -LR 0.0001 --eval-model LeNet --no-regen

#################################################
# Experiment on the Cifar-10 dataset
#################################################
# uv run -m main -MC 128 -NS cos -D cifar-10 -NCM 1 2 2 2 -AR 2 4 -NH 1 train -TBS 128 -TE 250 -TLR 0.0001
uv run -m main -MC 128 -NS cos -D cifar-10 -NCM 1 2 2 2 -AR 2 4 -NH 1 -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 -TE 250 -BS 128 -LR 0.0001 --eval-model ResNet20
# uv run -m main -MC 128 -NS cos -D cifar-10 -NCM 1 2 2 2 -AR 2 4 -NH 1 -TSR ddim100 -RTS -DM DDIM eval --num-gen-images -1 --gen-batch-size 256 -TE 250 -BS 128 -LR 0.0001 --eval-model ResNet20 --no-regen