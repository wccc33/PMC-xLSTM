# -*- coding: utf-8 -*-
"""Case-level dataset splitting.

Contains the legacy 5-block split (DiviData) and the paper protocol
split_cases_chronological (chronological 70/10/20 at case level).
"""
import datetime as _dt_module
import math

# 划分数据集，将原始数据按照时间顺序均分为5部分
# 每一部分选1/5作为测试集，剩下的数据作为训练集
import datetime as _dt_module
import math

dt = -1 # 0 以轨迹开始时间划分，-1 以轨迹结束时间划分

def sortByTime(elem):
    return elem[dt][1]

def sortByD(elem):
    return elem[dt][-7]

def sortByM(elem):
    return elem[dt][-8]

def sortByY(elem):
    return elem[dt][-4]

def DiviData(dataset, State):
    # 按轨迹分开
    orginal_trace = list()
    trace_temp = list()
    flag = dataset[0][0]
    for line in dataset:
        if flag == line[0]:
            trace_temp.append(line)
        else:
            orginal_trace.append(trace_temp)
            trace_temp = list()
            trace_temp.append(line)
        flag = line[0]
    # 轨迹按时间排序,去掉日期属性列
    orginal_trace.sort(key=sortByTime)
    for line1 in orginal_trace:
        for line2 in line1:
            line2.remove(line2[0])
            line2.remove(line2[0])
            line2.remove(line2[0])
    # 输入属性类别编号
    j = 0
    for line1 in orginal_trace:
        j += 1
        if j == len(State):
            break
        for i in range(1,len(line1)):
            if line1[0][j] != line1[i][j]:
                if State[j] == 1 or State[j] == 3:
                    State[j] += 1
                    break
    # 划分为5部分,每部分抽取1/5作为测试集，其他为训练集
    traceNum = len(orginal_trace)
    # 当轨迹数过少时，原有按25等分的策略会导致secNum为0，返回空训练集/测试集。
    # 增加小数据集的回退策略：采用80/20顺序划分，确保不为空。
    if traceNum < 25:
        split_index = max(1, int(traceNum * 0.8))
        Train = orginal_trace[:split_index]
        Test = orginal_trace[split_index:]
        # 若测试集为空，至少保留1条到测试集
        if len(Test) == 0 and len(Train) > 1:
            Test = [Train[-1]]
            Train = Train[:-1]
        return Train, Test, orginal_trace

    Train = []
    Test = []
    for i in range(5):
        secNum = int(traceNum / 25)
        for j in range(i * secNum * 5, i * secNum * 5 + secNum):
            Test.append(orginal_trace[j])
        for j in range(i * secNum * 5 + secNum, (i + 1) * secNum * 5):
            Train.append(orginal_trace[j])
    return Train,Test,orginal_trace


def DiviDataByTime(AllData, proportion, time):
    # 轨迹按时间排序,去掉日期属性列
    AllData.sort(key=sortByD)
    AllData.sort(key=sortByM)
    AllData.sort(key=sortByY)
    # 确定周期数
    if time == 'year':
        year = str(AllData[0][dt][-4])
        Datas = {year: []}
        for line in AllData:
            if year == str(line[dt][-4]):
                Datas[year].append(line)
            else:
                year = str(line[dt][-4])
                Datas[year] = []
                Datas[year].append(line)
    elif time == 'month':
        month = str(AllData[0][dt][-4]) + '/' + str(AllData[0][dt][-8])
        Datas = {month: []}
        for line in AllData:
            if month == str(line[dt][-4]) + '/' + str(line[dt][-8]):
                Datas[month].append(line)
            else:
                month = str(line[dt][-4]) + '/' + str(line[dt][-8])
                Datas[month] = []
                Datas[month].append(line)
    elif time == 'week':
        week = str(AllData[0][dt][-4]) + '/' + \
                str(_dt_module.date(AllData[0][dt][-4]+2000, AllData[0][dt][-8], AllData[0][dt][-7]).isocalendar()[1])
        Datas = {week: []}
        for line in AllData:
            if week == str(line[dt][-4]) + '/' + \
                      str(_dt_module.date(line[dt][-4]+2000, line[dt][-8], line[dt][-7]).isocalendar()[1]):
                Datas[week].append(line)
            else:
                week = str(line[dt][-4]) + '/' + \
                       str(_dt_module.date(line[dt][-4]+2000, line[dt][-8], line[dt][-7]).isocalendar()[1])
                Datas[week] = []
                Datas[week].append(line)
    elif time == 'day':
        day = str(AllData[0][dt][-4]) + '/' + str(AllData[0][dt][-8]) + '/' + str(AllData[0][dt][-7])
        Datas = {day: []}
        for line in AllData:
            if day == str(line[dt][-4]) + '/' + str(line[dt][-8]) + '/' + str(line[dt][-7]):
                Datas[day].append(line)
            else:
                day = str(line[dt][-4]) + '/' + str(line[dt][-8]) + '/' + str(line[dt][-7])
                Datas[day] = []
                Datas[day].append(line)
    # 按比例划分训练集和测试集
    timeNum = len(Datas)
    trainNum = math.floor(timeNum*proportion)
    Train = []
    Test = []
    Tests = {}
    for line in Datas:
        if trainNum == 0:
            for line2 in Datas[line]:
                Test.append(line2)
            Tests[line] = Datas[line]
        else:
            for line2 in Datas[line]:
                Train.append(line2)
            trainNum -= 1
    return Train, Test, Tests


# ---------------------------------------------------------------------------
# Paper protocol (Section 4.3): chronological case-level 70/10/20 split
# ---------------------------------------------------------------------------
from datetime import datetime as _datetime


def _parse_time(value):
    try:
        return _datetime.strptime(str(value), "%Y/%m/%d %H:%M:%S")
    except Exception:
        return _datetime.min


def split_cases_chronological(dataset, State, ratios=(0.70, 0.10, 0.20)):
    """Cases sorted by first-event timestamp, case-level 70/10/20 split.

    All prefixes of a case stay in one split. The first three columns
    (case id, start time, end time) are removed from each row in place, as in
    DiviData, so that the remaining columns match header.
    """
    grouped = {}
    order = []
    for row in dataset:
        cid = row[0]
        if cid not in grouped:
            grouped[cid] = []
            order.append(cid)
        grouped[cid].append(row)

    traces = [grouped[c] for c in order]
    traces.sort(key=lambda tr: _parse_time(tr[0][1]))

    n = len(traces)
    i1 = int(n * ratios[0])
    i2 = int(n * (ratios[0] + ratios[1]) + 1e-9)
    train = traces[:i1]
    val = traces[i1:i2]
    test = traces[i2:]
    all_traces = train + val + test

    j = 0
    for line1 in all_traces:
        j += 1
        if j == len(State):
            break
        for i in range(1, len(line1)):
            if line1[0][j] != line1[i][j]:
                if State[j] == 1 or State[j] == 3:
                    State[j] += 1
                break

    for tr in all_traces:
        for row in tr:
            del row[0:3]
    return train, val, test, all_traces
