import pathlib
import pickle
import struct
import typing as T

import numpy as np
import numpy.typing as npt
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


class GenerateImageDataset(Dataset):
    def __init__(self, generated_images: list[Image.Image] | npt.NDArray[np.uint8], transform: transforms.Compose):
        self._generated_images: list[Image.Image] | npt.NDArray[np.uint8] = generated_images
        self._transform: transforms.Compose = transform

    @T.override
    def __getitem__(self, index: int):
        img = self._generated_images[index]
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        data = self._transform(img)
        assert isinstance(data, torch.Tensor)
        return data

    def __len__(self):
        return len(self._generated_images)


class MNIST(Dataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_train: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.uint8 | np.uint]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.uint8 | np.uint]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(self._path, "MNIST", "train-images-idx3-ubyte")
        label_path = pathlib.Path(self._path, "MNIST", "train-labels-idx1-ubyte")

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(self._path, "MNIST", "t10k-images-idx3-ubyte")
        label_path = pathlib.Path(self._path, "MNIST", "t10k-labels-idx1-ubyte")

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    @property
    def data(self):
        if self._is_train:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_train:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_train(self):
        return self._is_train

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_train = True

    def test(self):
        self._is_train = False

    def __len__(self):
        if self._is_train:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_train:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_train:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class Cifar10(Dataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform=None,
        test_transform=None,
    ) -> None:
        super().__init__()

        self._path = path
        self._num_classes = 10
        self._image_inform = (3, 32, 32)
        self._is_train = is_train

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
                ]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
                    ),
                ]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        dataset_path = pathlib.Path(self._path, "cifar-10")

        data, label = [], []
        for i in range(1, 6):
            with open(dataset_path / f"data_batch_{i}", "rb") as file:
                origin_data = pickle.load(file, encoding="bytes")
            data.append(origin_data[b"data"])
            label.append(origin_data[b"labels"])

        data = np.stack(data)
        data = data.reshape(-1, *self._image_inform).transpose(0, 2, 3, 1)

        label = np.concatenate(label)
        return data, label

    def _read_test_data(self):
        dataset_path = pathlib.Path(self._path, "cifar-10")

        with open(dataset_path / "test_batch", "rb") as file:
            origin_data = pickle.load(file, encoding="bytes")

        data = origin_data[b"data"]
        label = origin_data[b"labels"]

        data = data.reshape(-1, *self._image_inform).transpose(0, 2, 3, 1)
        label = np.array(label)
        return data, label

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def data(self):
        if self._is_train:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_train:
            return self._train_label
        else:
            return self._test_label

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def is_train(self):
        return self._is_train

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_train = True

    def test(self):
        self._is_train = False

    def __len__(self):
        if self._is_train:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: T.Union[int, slice, T.Any]):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            return data, label
        else:
            raise TypeError(f"unknown index type: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_train:
            assert index >= 0 and index < len(self)
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < len(self)
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)

        if self._is_train:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)

        return data, label


class EMNIST_MNIST(Dataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_train: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.uint8 | np.uint]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.uint8 | np.uint]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = (
                np.fromfile(file, dtype=np.uint8)
                .reshape(num, row, col)
                .transpose(0, 2, 1)
            )

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_MNIST", "emnist-mnist-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = (
                np.fromfile(file, dtype=np.uint8)
                .reshape(num, row, col)
                .transpose(0, 2, 1)
            )

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    @property
    def data(self):
        if self._is_train:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_train:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_train(self):
        return self._is_train

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_train = True

    def test(self):
        self._is_train = False

    def __len__(self):
        if self._is_train:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_train:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_train:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class EMNIST_Digits(Dataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 10
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_train: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.uint8 | np.uint]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.uint8 | np.uint]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Digits", "emnist-digits-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    @property
    def data(self):
        if self._is_train:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_train:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_train(self):
        return self._is_train

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_train = True

    def test(self):
        self._is_train = False

    def __len__(self):
        if self._is_train:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_train:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_train:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label


class EMNIST_Letters(Dataset):
    def __init__(
        self,
        path: str | pathlib.Path,
        is_train: bool = True,
        train_transform: transforms.Compose | None = None,
        test_transform: transforms.Compose | None = None,
    ) -> None:
        super().__init__()

        self._path: str | pathlib.Path = path
        self._num_classes: int = 26
        self._image_inform: tuple[int, int, int] = (1, 28, 28)
        self._is_train: bool = is_train

        self._train_data: npt.NDArray[np.uint8]
        self._train_label: npt.NDArray[np.uint8 | np.uint]
        self._test_data: npt.NDArray[np.uint8]
        self._test_label: npt.NDArray[np.uint8 | np.uint]

        self._train_data, self._train_label = self._read_train_data()
        self._test_data, self._test_label = self._read_test_data()

        if train_transform is None:
            self._train_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
            )
        else:
            self._train_transform = train_transform

        if test_transform is None:
            self._test_transform: transforms.Compose = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            )
        else:
            self._test_transform = test_transform

    def _read_train_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-train-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-train-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    def _read_test_data(self):
        data_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-test-images-idx3-ubyte"
        )
        label_path = pathlib.Path(
            self._path, "EMNIST_Letters", "emnist-letters-test-labels-idx1-ubyte"
        )

        with open(data_path, "rb") as file:
            _, num, row, col = struct.unpack(">IIII", file.read(16))
            data = np.fromfile(file, dtype=np.uint8).reshape(num, row, col)

        with open(label_path, "rb") as file:
            _, num = struct.unpack(">II", file.read(8))
            label = np.fromfile(file, dtype=np.uint8).reshape((num,))

        return data, label

    @property
    def data(self):
        if self._is_train:
            return self._train_data
        else:
            return self._test_data

    @property
    def label(self):
        if self._is_train:
            return self._train_label
        else:
            return self._test_label

    @property
    def is_train(self):
        return self._is_train

    @property
    def image_inform(self):
        return self._image_inform

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def train_transform(self):
        return self._train_transform

    @property
    def test_transform(self):
        return self._test_transform

    def train(self):
        self._is_train = True

    def test(self):
        self._is_train = False

    def __len__(self):
        if self._is_train:
            return self._train_label.shape[0]
        else:
            return self._test_label.shape[0]

    def __getitem__(self, index: int | slice | T.Any):
        if isinstance(index, int):
            return self._get_one_item(index)
        elif isinstance(index, slice):
            data, label = [], []
            for i in range(*index.indices(len(self))):
                dt, lbl = self._get_one_item(i)
                data.append(dt)
                label.append(lbl)

            data = torch.stack(data)
            label = torch.tensor(label, dtype=torch.long)
            return data, label
        else:
            raise TypeError(f"index is invalid: {type(index)}")

    def _get_one_item(self, index: int):
        if self._is_train:
            assert index >= 0 and index < self._train_data.shape[0]
            data, label = self._train_data[index], int(self._train_label[index])
        else:
            assert index >= 0 and index < self._test_data.shape[0]
            data, label = self._test_data[index], int(self._test_label[index])

        img = Image.fromarray(data)
        if self._is_train:
            data = self._train_transform(img)
        else:
            data = self._test_transform(img)
        return data, label
