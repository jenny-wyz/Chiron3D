import torch
from torch.utils.data import Dataset
import pyfaidx
import cooler
import numpy as np
import pandas as pd
import os
from src.models.dataset.utils import get_feature, onehotencode_dna, get_matrix
from src.models.dataset.augments import shift_aug, reverse_complement, gaussian_noise, reverse_complement_sample


class GenomicDataset(Dataset):
    BORZOI_INPUT = 524288

    def __init__(self, regions_file_path, cool_file_path, fasta_dir, genomic_feature_path=None,
                 mode="train", val_chroms=None, test_chroms=None, use_pretrained_backbone=False,
                 use_aug=False, resolution=400, n_bins=256, flank=None, oe_target=False,
                 loop_file=None, balance=False, matrix_scale=1.0, expected_file=None, bad_bins_file=None,
                 aux_cool_path=None, aux_matrix_scale=1.0, aux_expected_file=None, aux_bad_bins_file=None, shift_bins=9):
        """
        Args:
            regions_file_path (str): Path to the .bed file with the genomic regions.
            cool_file_path (str): Path to the .cool file with HiChIP data.
            fasta_dir (str): Directory containing chromosome FASTA files.
            genomic_feature_path (str, optional): Path to the folder with .bw files with the genomic feature data. Defaults to None.
            mode (str): One of "train", "val", "test" to specify the dataset mode.
            val_chroms (list, optional): List of chromosomes for validation. Defaults to None.
            test_chroms (list, optional): List of chromosomes for testing. Defaults to None.
            use_pretrained_backbone (bool): Whether to use Enformer/Borzoi for embeddings. Defaults to False.
        """
        self.regions_file_path = regions_file_path
        self.cool_file_path = cool_file_path
        self.fasta_dir = fasta_dir
        self.genomic_feature_path = genomic_feature_path
        self.mode = mode

        self.bw_files = self._get_bw_files()
        self.val_chroms = set(val_chroms or [])
        self.test_chroms = set(test_chroms or [])
        self.regions = self._read_regions_file()
        self.cool = self._initialize_cooler()
        self._chrom_set = set(self.cool.chromnames)
        self.filtered_regions = self._filter_regions_by_mode()

        self.resolution = int(resolution)
        self.n_bins = int(n_bins)
        self.target_span = self.n_bins * self.resolution
        if flank is None:                                  # Borzoi: fixed 524,288 bp input
            self.flank = (self.BORZOI_INPUT - self.target_span) // 2
        else:                                              # local trunk: choose your own context
            self.flank = int(flank)
        self.input_width = self.target_span + 2 * self.flank
        assert self.flank >= 0 and self.input_width % 2 == 0

        self.use_aug = use_aug
        self.shift_bins = int(shift_bins)   # v7
        self.use_pretrained_backbone = use_pretrained_backbone
        self.dna_channels = 4 if use_pretrained_backbone else 5

        self.oe_target = oe_target
        self.balance = bool(balance)
        self.matrix_scale = float(matrix_scale)
        self.bad_bins = None
        self.expected_2d = None
        if bad_bins_file is None and (oe_target or self.balance):
            bad_bins_file = "data/bad_bins_800_bal.npz" if self.balance else "data/bad_bins_800.npz"
        if expected_file is None and oe_target:
            expected_file = "data/expected_log_800_bal.npy" if self.balance else "data/expected_log_800.npy"
        if oe_target:
            prof = np.load(expected_file)
            assert len(prof) >= self.n_bins, f"{expected_file} has {len(prof)} diagonals, need {self.n_bins}"
            d = np.abs(np.arange(self.n_bins)[:, None] - np.arange(self.n_bins)[None, :])
            self.expected_2d = torch.tensor(prof[d], dtype=torch.float32)
        if oe_target or self.balance:
            z = np.load(bad_bins_file, allow_pickle=True)
            self.bad_bins = {"chrom": z["chrom"], "start": z["start"], "bad": z["bad"]}
            print(f"[GenomicDataset] mode={mode} balance={self.balance} scale={self.matrix_scale:g} "
                  f"oe_target={oe_target} expected={expected_file} bad_bins={bad_bins_file}")

        # v8: optional second tissue (same windows, same transform, own expected and bad bins)
        self.aux_cool = None
        if aux_cool_path:
            assert self.balance, 'v8 aux target needs --balance'
            assert aux_bad_bins_file, 'v8 aux target needs --aux-bad-bins-file'
            self.aux_cool = cooler.Cooler(aux_cool_path)
            assert self.aux_cool.binsize == self.resolution, (
                f'aux cooler bin size {self.aux_cool.binsize} != resolution {self.resolution}')
            self.aux_matrix_scale = float(aux_matrix_scale)
            self._aux_chroms = set(self.aux_cool.chromnames)
            z = np.load(aux_bad_bins_file, allow_pickle=True)
            self.aux_bad_bins = {'chrom': z['chrom'], 'start': z['start'], 'bad': z['bad']}
            self.aux_expected_2d = None
            if oe_target:
                assert aux_expected_file, 'v8 aux target with --oe-target needs --aux-expected-file'
                prof2 = np.load(aux_expected_file)
                assert len(prof2) >= self.n_bins, f'{aux_expected_file} too short'
                d2 = np.abs(np.arange(self.n_bins)[:, None] - np.arange(self.n_bins)[None, :])
                self.aux_expected_2d = torch.tensor(prof2[d2], dtype=torch.float32)
            print(f'[GenomicDataset] mode={mode} AUX target {aux_cool_path} scale={self.aux_matrix_scale:g} '
                  f'expected={aux_expected_file} bad_bins={aux_bad_bins_file}')

        self.loops = None
        if loop_file:
            lp = pd.read_csv(loop_file, sep="\t")
            g = (lp.groupby("loop.ID")
                   .agg(chr=("anchor.chr", "first"), nchr=("anchor.chr", "nunique"),
                        s1=("anchor.summit", "min"), s2=("anchor.summit", "max"),
                        typ=("loop.type", "first")).reset_index())
            g = g[(g.nchr == 1) & (g.typ == "intra_TAD")]
            g = g[~g.chr.isin(self.test_chroms)]          # never materialise test loops
            self.loops = g
            print(f"[GenomicDataset] mode={mode} loop table: {len(g)} intra-TAD loops "
                  f"on {sorted(g.chr.unique())}")

    def __len__(self):
        return len(self.filtered_regions)

    def _get_bw_files(self):
        if self.genomic_feature_path is None:
            return []
        bw_files = [self.genomic_feature_path + "/" + f for f in os.listdir(self.genomic_feature_path) if f.endswith('.bw')]
        return bw_files

    def _read_regions_file(self):
        """Reads the regions file and returns a list of regions."""
        df = pd.read_csv(self.regions_file_path, sep='\t', names=["chr", "region_start", "region_end"])

        return df.to_dict('records')

    def _initialize_cooler(self):
        """Initializes the COOL object."""
        return cooler.Cooler(self.cool_file_path)

    def _filter_regions_by_mode(self):
        """Filters regions based on the dataset mode."""
        if self.mode == "train":
            return [
                region for region in self.regions
                if region.get("chr") not in self.val_chroms and region.get("chr") not in self.test_chroms
            ]
        elif self.mode == "val":
            return [region for region in self.regions if region.get("chr") in self.val_chroms]
        elif self.mode == "test":
            return [region for region in self.regions if region.get("chr") in self.test_chroms]
        elif self.mode == "all":
            return self.regions
        else:
            raise ValueError("Invalid mode. Choose from 'all', 'train', 'val', or 'test'.")

    def _normalize_chrom(self, chrom):
        """
        Different cool files have different standards for naming. This
        return a chromosome name that definitely exists in chromnames of the cool file.
        """
        if chrom in self._chrom_set:
            return chrom
        # strip “chr” if present
        if chrom.startswith("chr") and chrom[3:] in self._chrom_set:
            return chrom[3:]
        raise KeyError(f"Chromosome '{chrom}' not found in cooler file. "
                       f"Available: {list(self._chrom_set)[:5]}…")

    def build_output(self, chrom, output):
        target_start = output["region_start"]
        target_end = output["region_end"]
        win_start = target_start - self.flank
        win_end = win_start + self.input_width

        fasta = pyfaidx.Fasta(f"{self.fasta_dir}/{output['chr']}.fa")
        seq = fasta[output['chr']][win_start:win_end].seq
        assert len(seq) == self.input_width, (
            f"{output['chr']}:{win_start}-{win_end} gave {len(seq)} bp, "
            f"expected {self.input_width} -- regenerate the bed with a larger edge margin")
        sequence = onehotencode_dna(seq, self.dna_channels)

        matrix = get_matrix(self.cool, chrom, target_start, target_end,
                            balance=self.balance, matrix_scale=self.matrix_scale)
        assert matrix.shape == (self.n_bins, self.n_bins), (
            f"matrix {tuple(matrix.shape)} != ({self.n_bins}, {self.n_bins}) at "
            f"{chrom}:{target_start}-{target_end}")

        if self.oe_target:
            matrix = matrix - self.expected_2d
        if self.bad_bins is not None:
            bb = self.bad_bins
            sel = ((bb["chrom"] == output["chr"]) &
                   (bb["start"] >= target_start) & (bb["start"] < target_end))
            good = torch.ones(self.n_bins, dtype=torch.float32)
            idx = (bb["start"][sel] - target_start) // self.resolution
            good[idx[bb["bad"][sel]]] = 0.0
            output["mask"] = good[:, None] * good[None, :]
        else:
            output["mask"] = torch.ones(self.n_bins, self.n_bins)

        if self.aux_cool is not None:                       # v8: second tissue, same window
            c2 = output['chr'] if output['chr'] in self._aux_chroms else output['chr'][3:]
            m2 = get_matrix(self.aux_cool, c2, target_start, target_end,
                            balance=True, matrix_scale=self.aux_matrix_scale)
            assert m2.shape == (self.n_bins, self.n_bins), f'aux matrix {tuple(m2.shape)}'
            if self.aux_expected_2d is not None:
                m2 = m2 - self.aux_expected_2d
            bb2 = self.aux_bad_bins
            sel2 = ((bb2['chrom'] == output['chr']) &
                    (bb2['start'] >= target_start) & (bb2['start'] < target_end))
            good2 = torch.ones(self.n_bins, dtype=torch.float32)
            idx2 = (bb2['start'][sel2] - target_start) // self.resolution
            good2[idx2[bb2['bad'][sel2]]] = 0.0
            output['matrix2'] = m2
            output['mask2'] = good2[:, None] * good2[None, :]

        hm = torch.zeros(self.n_bins, self.n_bins)
        if self.loops is not None:
            sub = self.loops[(self.loops.chr == output["chr"]) &
                             (self.loops.s1 >= target_start) & (self.loops.s2 < target_end)]
            for s1, s2 in zip(sub.s1, sub.s2):
                i = (s1 - target_start) // self.resolution
                j = (s2 - target_start) // self.resolution
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if 0 <= i + di < self.n_bins and 0 <= j + dj < self.n_bins:
                            v = float(np.exp(-(di * di + dj * dj) / 2.0))
                            hm[i + di, j + dj] = max(hm[i + di, j + dj], v)
                            hm[j + dj, i + di] = max(hm[j + dj, i + di], v)
        output["loop_hm"] = hm

        features = []
        for file_path in self.bw_files:
            features.append(get_feature(file_path, output['chr'], win_start, win_end))
        features_tensor = torch.cat(features, dim=0) if features else None

        # if self.use_aug:
        #     sequence, features_tensor, matrix = reverse_complement(sequence, features_tensor, matrix, chance=0.5)

        if features_tensor is not None:
            output["features"] = features_tensor
        output["matrix"] = matrix
        output["sequence"] = sequence
        output["win_start"] = win_start
        output["win_end"] = win_end

        return output

    def __getitem__(self, idx):
        output = self.filtered_regions[idx].copy()
        output["region_start"] = int(output["region_start"])
        output["region_end"] = int(output["region_end"])
        chrom = self._normalize_chrom(output['chr'])
        chrom_len = self.cool.chromsizes[chrom]

        if self.mode == "train":
            output["region_start"], output["region_end"] = shift_aug(
                chrom_len, output["region_start"], output["region_end"],
                resolution=self.resolution, flank=self.flank, shift_bins=self.shift_bins)

        output = self.build_output(chrom, output)
        if self.mode == "train" and self.use_aug:
            output = reverse_complement_sample(output, chance=0.5)
        return output
