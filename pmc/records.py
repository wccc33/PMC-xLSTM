# -*- coding: utf-8 -*-
"""Light-weight attribute container shared by the data-preparation routines."""


class DataRecord:
    """Namespace used to hold the converted log and its splits.

    Attributes are populated by :func:`pmc.log_convert.LogC` and
    :mod:`pmc.split` (Convert, header, ConvertReflact, State, Train, Val,
    Test, TrainT, AllData, ...).
    """

    def __init__(self):
        self.Convert = list()
        self.AllData = list()
        self.header = []
        self.ConvertReflact = []
        self.FilterLog = list()
        self.Train = list()
        self.Test = list()
        self.Train_X = list()
        self.Train_Y = list()
        self.Test_X = list()
        self.Test_Y = list()
        self.model = []
        self.Metric = []
