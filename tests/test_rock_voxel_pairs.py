"""Exercise the real pair loader with tiny on-disk images and metadata."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.datasets import ImageFolder

from src.dataloader import dataset_rock_voxel_perm as loader


class PairMetadataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.csv = root / "microct_0114_random_labels.csv"
        self.csv.write_text(
            "Created_label,Label,GI,NI,Size,Depth,Image,Pixelsize,Porosity,Permeability\n"
            "AA02,0,0,0,0,0,B,2,0.40,400\n"
            "AA01,0,0,0,0,0,A,2,0.20,40\n"
            "AA03,0,0,0,0,0,C,2,0.21,40\n"
        )
        for name, value in (("AA01", 10), ("AA02", 20), ("AA03", 30)):
            folder = root / "images" / name
            folder.mkdir(parents=True)
            Image.new("L", (2, 2), value).save(folder / "slice.png")
        self.images = ImageFolder(str(root / "images"))

    def pair(self, first, second, train):
        dataset = loader.Microct_large_Dataset(
            self.images, should_invert=False, train=train
        )
        samples = [self.images.imgs[first], self.images.imgs[second]]
        with (
            patch.object(loader.random, "choice", side_effect=samples),
            patch.object(loader.random, "randint", return_value=int(first == second)),
        ):
            return dataset[0]

    def test_metadata_follows_each_image(self):
        # Permeability is log10(permeability / pixelsize**2) / 5.
        expected = [torch.tensor([[0.20, 0.20]]), torch.tensor([[0.40, 0.40]])]
        for train in (True, False):
            for a, b in ((0, 1), (1, 0), (0, 0)):
                with self.subTest(train=train, first=a, second=b):
                    img0, img1, d0, d1, same, similar = self.pair(a, b, train)
                    self.assertEqual(img0.getpixel((0, 0))[0], 10 * (a + 1))
                    self.assertEqual(img1.getpixel((0, 0))[0], 10 * (b + 1))
                    torch.testing.assert_close(d0, expected[a])
                    torch.testing.assert_close(d1, expected[b])
                    self.assertEqual(same.item(), int(a == b))
                    self.assertEqual(similar.item(), int(a == b))

    def test_different_classes_can_have_similar_properties(self):
        _, _, _, d1, same, similar = self.pair(0, 2, train=True)
        torch.testing.assert_close(d1, torch.tensor([[0.21, 0.20]]))
        self.assertEqual(same.item(), 0)
        self.assertEqual(similar.item(), 1)

    def test_missing_or_duplicate_metadata_is_not_a_valid_pair(self):
        rows = self.csv.read_text().splitlines()
        for count in (0, 2):
            with self.subTest(count=count):
                self.csv.write_text("\n".join(rows[:1] + [rows[1]] * count + rows[2:]))
                with self.assertRaisesRegex(ValueError, "AA02"):
                    self.pair(0, 1, train=False)
