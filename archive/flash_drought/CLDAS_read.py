#-*- coding: utf-8 -*-
"""
1.数据读入nc
2.将日尺度的土壤水分转化为侯尺度
3.将多年土壤水分转化为分位数
4.识别骤旱事件(开始，结束，持续，烈度等):两个版本

"""

import netCDF4
from osgeo import gdal
import numpy as np
import os
import glob
import datetime#新增
import matplotlib.pyplot as plt
from scipy.stats import rankdata
import csv
import ast
import pandas as pd
import time
from multiprocessing import Pool, cpu_count

from Fengyun4nc.DryIndex import DroughtEvents

# 读取一个单一图层的nc文件,并输出data和经纬度（可选）
def read_nc(nc_path, variable_name ='SOILLIQ',Nodata = 1e+36):
    dataset = netCDF4.Dataset(nc_path)
    data = np.array(dataset[variable_name])
    if variable_name == 'LON' or variable_name == 'LAT':
        pass
    else:
        data[data == Nodata] = np.nan  # 将不合理值替换为NaN
    return data

 # """判断是否为闰年"""
def is_leap_year(year):

    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

# """计算给定日期是一年中的第几天"""
def get_day_of_year(date):

    start_of_year = datetime.datetime(date.year, 1, 1)
    delta = date - start_of_year
    return delta.days + 1

#求一年的侯（5日）平均
def meanhou(all_nc, Year):
    """
    计算一年中每个五日（或六日，对于闰年的2月29日）时段的平均土壤湿度。

    参数:
    all_nc (numpy.ndarray): 一个三维数组，包含每天的土壤湿度数据。
     Year (int): 包含要处理的年份的列表。


    返回:
    numpy.ndarray: 一个三维数组，包含每个时段（五日或六日）的平均土壤湿度。
    """
    period_means = []
    time_steps_per_period = 5 #time_steps_per_period (int, 可选): 每个时段的时间步长数，默认为5天。对于闰年的2月29日，将设置为6天。

    if is_leap_year(Year):
        # 闰年处理

        # 分割成普通时段和包含2月29日的特殊时段
        for i in range(0, 55, time_steps_per_period):
            period_data = all_nc[i:i + time_steps_per_period-1, :, :]
            # print(i,i + time_steps_per_period-1)
            # # 计算平均土壤湿度（使用np.nanmean以忽略NaN值）
            mean_soilliq_period = np.nanmean(period_data, axis=0)
            period_means.append(mean_soilliq_period)

        i =55
        period_data = all_nc[i:i + time_steps_per_period-1+1, :, :]
        # print(i, i + time_steps_per_period-1+1)
        # 计算平均土壤湿度（使用np.nanmean以忽略NaN值）
        mean_soilliq_period = np.nanmean(period_data, axis=0)
        period_means.append(mean_soilliq_period)

        for i in range(61, 366, time_steps_per_period):
            period_data = all_nc[i:i + time_steps_per_period - 1, :, :]
            # print(i, i + time_steps_per_period - 1)
            # 计算平均土壤湿度（使用np.nanmean以忽略NaN值）
            mean_soilliq_period = np.nanmean(period_data, axis=0)
            period_means.append(mean_soilliq_period)
    else:
        # 平年处理（简单，只有5天时段）
        for i in range(0, 365, time_steps_per_period):
            # print(i, i + time_steps_per_period - 1)
            period_data = all_nc[i:i + time_steps_per_period-1, :, :]
            mean_soilliq_period = np.nanmean(period_data, axis=0)
            period_means.append(mean_soilliq_period)

    # 将结果转换为NumPy数组
    period_means_array = np.array(period_means)
    return period_means_array

#将array转换为nc并输出到文件夹
def array_to_nc(data, output_folder, filename_prefix):
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 构建完整的输出文件路径
    output_file = f"{filename_prefix}.nc"
    full_output_path = os.path.join(output_folder, output_file)

    if len(data.shape) ==3:
        #  假设数据形状为 (z, y, x)，其中z=73
        z_dim, y_dim, x_dim = data.shape

        # 创建NetCDF文件
        ncfile = netCDF4.Dataset(full_output_path, 'w', format='NETCDF4')

        # 定义维度
        z_dim_nc = ncfile.createDimension('z', z_dim)
        y_dim_nc = ncfile.createDimension('y', y_dim)
        x_dim_nc = ncfile.createDimension('x', x_dim)

        # 创建变量
        data_var = ncfile.createVariable('data', np.float32, ('z', 'y', 'x',))

    if len(data.shape) == 2:
        #  假设数据形状为 (z, y, x)，其中z=73
        y_dim, x_dim = data.shape

        # 创建NetCDF文件
        ncfile = netCDF4.Dataset(full_output_path, 'w', format='NETCDF4')

        # 定义维度
        y_dim_nc = ncfile.createDimension('y', y_dim)
        x_dim_nc = ncfile.createDimension('x', x_dim)

        # 创建变量
        data_var = ncfile.createVariable('data', np.float32, ('y', 'x',))


    # 填充数据变量
    data_var[:] = data

    # 关闭NetCDF文件
    ncfile.close()

    print(f'NetCDF file saved to {full_output_path}')

# 将NC转换为栅格
def to_tif(data_arrays, lon, lat, out_path, base_file_name='output'):
    """
    将多个 NumPy 数组（包括经度和纬度，但经度纬度不保存为波段）转换为 GeoTIFF 格式。

    参数:
    data_arrays (list of numpy.ndarray): 要保存为 GeoTIFF 波段的 NumPy 数组列表。
    lon (numpy.ndarray): 经度数据。
    lat (numpy.ndarray): 纬度数据。用于设置地理变换，但不保存为波段。
    out_path (str): 输出 GeoTIFF 文件的路径。
    base_file_name (str, 可选): 输出文件名的基础部分。默认值为 'output'。

    返回:
    None
    """
    # 构建输出文件名
    tif_file_name = f"{base_file_name}.tif"
    output_path = os.path.join(out_path, tif_file_name)

    # 创建 GeoTIFF 文件
    driver = gdal.GetDriverByName("GTiff")
    if data_arrays.ndim < 2:
        print(f'One of the data arrays has less than 2 dimensions. Data has failed to convert to {output_path}.')
    if data_arrays.ndim == 2:
        bands = 1
    if data_arrays.ndim == 3:
        bands = len(data_arrays)
    outdata = driver.Create(
        output_path,
        lon.shape[0],  # x 方向像素数（经度数组的第一维）
        lat.shape[0],  # y 方向像素数（纬度数组的第一维）
        bands,  # 波段数
        gdal.GDT_Float32  # 数据类型
    )

    # 设置地理变换信息
    geotransform = (
        lon.min(),  # 左上角 x 坐标
        (lon.max() - lon.min()) / (lon.shape[0] - 1),  # x 像素大小
        0,  # x 旋转（通常为 0）
        lat.min(),  # 左上角 y 坐标（注意：纬度从上到下，所以使用最大值）
        0,  # y 旋转（通常为 0）
        -(lat.min() - lat.max()) / (lat.shape[0] - 1)  # y 像素大小（注意：负值，因为纬度从上到下）
    )
    outdata.SetGeoTransform(geotransform)

    # 设置投影为 WGS84
    proj_str = 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]'
    outdata.SetProjection(proj_str)

    # 写入数据到波段
    if data_arrays.ndim == 2:
        outband = outdata.GetRasterBand(1)
        outband.WriteArray(data_arrays.astype(np.float32))  # 确保数据类型为 float32
        outband.FlushCache()
    if data_arrays.ndim == 3:
        for idx, data in enumerate(data_arrays):
            outband = outdata.GetRasterBand(idx + 1)
            outband.WriteArray(data.astype(np.float32))  # 确保数据类型为 float32
            outband.FlushCache()  # 刷新缓存（可选，但在写入大量数据时是个好习惯）

    # 刷新并关闭文件
    outdata.FlushCache()
    outdata = None

    print(f"Data has been converted to {output_path}")

#读取存储的侯nc
def read_nc_and_extract_value(nc_file_path, time_index):
    # 打开NetCDF文件
    ncfile = netCDF4.Dataset(nc_file_path, 'r')

    # 读取变量
    data = ncfile.variables['data'][:]


    # 提取固定位置的值
    value = data[time_index, :,:]

    # 关闭NetCDF文件
    ncfile.close()

    return value

#时间段生成
def day_range(bgn, end):
    fmt = '%Y%m%d'
    begin = datetime.datetime.strptime(bgn, fmt)
    #begin = datetime.datetime(int(str(bgn)[0:4]), int(str(bgn)[4:6]), int(str(bgn)[6:8]))
    end = datetime.datetime.strptime(end, fmt)
    delta = datetime.timedelta(days=1)

    interval = int((end - begin).days) + 1

    return [begin + delta * i for i in range(0, interval, 1)]

#计算分位数对应的值
def calculate_percentiles(rzsm_data, percentiles):
    # 获取数组的维度
    time_steps, lat_points, lon_points = rzsm_data.shape

    # 初始化一个与(lat_points, lon_points, len(percentiles))形状相同的数组来存储所有分位数
    if len(percentiles) ==1:
        percentile_values = np.empty((lat_points, lon_points))
        percentile_values.fill(np.nan)  # 可选：用NaN填充初始数组，表示未知或缺失值

        # 使用np.nanpercentile计算每个经纬度点的百分位数
        # 注意：np.nanpercentile的axis参数设置为0，因为我们想要对每个(lat, lon)点的时间序列计算百分位数
        percentile_values = np.nanpercentile(rzsm_data, percentiles[0], axis=0)
    else:
        percentile_values = np.empty((lat_points, lon_points, len(percentiles)))

        percentile_values.fill(np.nan)  # 可选：用NaN填充初始数组，表示未知或缺失值

        # 使用np.nanpercentile计算每个经纬度点的百分位数
        # 注意：np.nanpercentile的axis参数设置为0，因为我们想要对每个(lat, lon)点的时间序列计算百分位数
        for i, percentile in enumerate(percentiles):
            percentile_values[:, :, i] = np.nanpercentile(rzsm_data, percentile, axis=0)

    return percentile_values

#针对1维数组将数据转化为历史分位数：
def convert_percentiles(arr):
    # 检查数组是否为空或全为NaN
    if arr.size == 0 or np.all(np.isnan(arr)):
        percentiles = np.full_like(arr, np.nan)

    # 使用rankdata计算排名，处理重复值，并保留NaN
    ranks = rankdata(arr, method='average',nan_policy = 'omit')
    # 排除NaN的计数来计算有效的元素数量
    valid_count = np.sum(~np.isnan(arr))

    # 将排名转换为百分位数，注意处理全为NaN的特殊情况已经在前面排除了
    percentiles = (ranks - np.isnan(ranks).astype(int)) / valid_count * 100

    # 由于NaN的排名可能是任意的（但在这里我们保留了NaN的原始排名，即NaN），
    # 我们不需要再次将它们的百分位数设置为NaN，因为nan_option='keep'已经保证了这一点。
    # 但是，由于我们添加了np.isnan(ranks).astype(int)到分子中，当ranks为NaN时，
    # 这会确保对应的百分位数也是NaN（尽管在这个特定实现中，由于我们之前已经检查了全NaN的情况，
    # 这一步实际上是多余的，但为了代码的清晰性，我还是保留了它）。

    # 注意：这里我们假设valid_count至少为1（由于前面的检查，这是成立的）。
    percentiles_rounded = np.round(percentiles, 5)

    return percentiles_rounded

#针对3维数组将数据转化为历史分位数：
def convert_arr_percentiles(rzsm_data):
    # 获取数组的维度
    time_steps, lat_points, lon_points = rzsm_data.shape

    # 初始化一个与(lat_points, lon_points, len(percentiles))形状相同的数组来存储所有分位数

    percentile_values = np.empty_like(rzsm_data)

    for lat_point in range(lat_points):
        for lon_point in range(lon_points):
            temp = rzsm_data[:, lat_point, lon_point]
            percentile_values[:, lat_point, lon_point] = convert_percentiles(temp)

    return percentile_values


#基于起止事件求侯日期
def generate_dates(start_date, end_date, interval_days=5):
    # 将字符串转换为datetime对象（如果输入是字符串的话）
    # 如果输入已经是datetime对象，则这一步可以省略
    # start_date = datetime.datetime.strptime(start_date, '%Y-%m-%d')
    # end_date = datetime.datetime.strptime(end_date, '%Y-%m-%d')

    # 创建一个空列表来存储日期
    date_list = []

    # 使用当前日期作为起始点
    current_date = start_date

    # 循环直到当前日期超过结束日期
    while current_date <= end_date:
        # 将当前日期添加到列表中
        date_list.append(current_date.date())  # 使用.date()来获取date对象，如果不需要时间部分的话

        # 计算下一个日期（当前日期加上间隔天数）
        current_date += datetime.timedelta(days=interval_days)

    # 返回日期列表
    return date_list

# """生成一年的候日期列表，每5天（或6天，闰年2月29日）为一候，共73候"""
def generate_hou_dates(year, start=1,end=73):
    """生成一年的候日期列表，每5天（或6天，闰年2月29日）为一候，共73候"""

    start_date = datetime.date(year, 1, 1)
    hou_dates = [start_date]
    days_in_hou = 5  # 默认每候5天

    for hou in range(73):
        # 如果是闰年且当前候包含2月29日，则设置为6天
        if is_leap_year(year):
            if hou > 10:
                hou_dates.append(start_date + datetime.timedelta(days=(hou+1) * 5+1))
            else:
                hou_dates.append(start_date + datetime.timedelta(days=(hou + 1) * 5))
        else:
            # 非闰年或当前候不是包含2月29日的候
            hou_dates.append(start_date + datetime.timedelta(days=(hou+1) * 5))


    return hou_dates[start-1:end]

# """根据输入的日期，返回对应的候"""
def get_hou_for_date(date_str):
    """将日期字符串转换为侯编号"""
    date = datetime.datetime.strptime(date_str, '%Y%m%d')
    year = date.year
    start_of_year = datetime.datetime(year, 1, 1)

    # 计算从年初到给定日期的天数差
    days_passed = (date - start_of_year).days


    # 如果是闰年，并且日期在2月29日之后，需要检查2月29日是否影响侯的划分
    if is_leap_year(year):
        feb_29 = datetime.datetime(year, 2, 29)
        if date > feb_29:
            hou_number = ((days_passed-1 )// 5) + 1
        else:
            hou_number = (days_passed // 5) + 1
    else:
        hou_number = (days_passed // 5) + 1

    return hou_number

#第一版骤旱识别函数，仅识别onset时期（smp>20截止）
#下第一版，写的平均下降率（avg_descent_rate）<5（错误） 应该是大于0.05
def find_drought_events(all_nc):
    # 获取骤旱开始的时间，结束的时间，持续时长，这里时间用编号代替，后面结合日期list输出日期
    #骤旱判断标准：参考Yuan, 2019
    # 生成一个空的开始，结束，持续时长，
    startend_list = []

    x_size, y_size = all_nc.shape[1], all_nc.shape[2]
    for x in range(x_size):
        for y in range(y_size):
            # print(x,y)
            arr = all_nc[:, x, y]

            # 初始化变量来存储结果
            results = []

            # 遍历数组，查找连续小于20的元素
            start = -1
            count = 0
            descent_rates = []
            arrs = []

            if np.sum(~np.isnan(arr)) > 5:

                for i in range(1, len(arr)):
                    if arr[i] < 20:
                        # 检查前一位数是否大于40
                        # if i > 0 and arr[i - 1] > 40:
                        #     # 开始新的连续序列
                        #     start = i - 1  # 注意这里要减1，因为序列是从上一个数开始的
                        if start ==-1:
                            #修改为前面3个数字（或前面所有数），任意一个数大于40，即可
                            if (i == 1 and arr[i-1] >= 40) or (i <4 and i >1 and any(num >= 40 for num in arr[:i]) ) or (i >= 4 and any(num >= 40 for num in arr[i-3:i])):
                            # if (i >0 and any(num >= 40 for num in arr[:i])):
                                start = i - 1


                        # 计算下降率（仅当start已经设置时，即我们已经在连续序列中）
                        if start != -1:
                            arrs.append(arr[i])
                            rate = (arr[i - 1] - arr[i]) / arr[i - 1]
                            descent_rates.append(rate)
                            count += 1
                    else:
                        # 检查之前的连续序列是否满足条件
                        if count > 3 and len(descent_rates) > 0:
                            avg_descent_rate = np.nanmean(descent_rates)
                            avg_arrs = np.nanmean(arrs)
                            if avg_descent_rate > 0.05:  # 下降率小于5%  (第一版错误，不是<5 而是大于0.05)
                                results.append((x,y))
                                results.append((start, i - 1, count, avg_descent_rate, 40-avg_arrs, np.nanmax(arrs),np.nanmin(arrs),np.nanstd(arrs),
                                                np.nanmax(descent_rates),np.nanmin(descent_rates),np.nanstd(descent_rates)))

                        # 重置变量以开始新的搜索
                        start = -1
                        count = 0
                        descent_rates = []

                # 检查数组的最后一个连续序列（如果它存在且符合条件）
                if count > 3 and len(descent_rates) > 0:
                    avg_descent_rate = np.mean(descent_rates)
                    avg_arrs = np.mean(arrs)
                    if avg_descent_rate > 0.05:  # 下降率小于5%  (第一版错误，不是<5 而是大于0.05)
                        results.append((x, y))
                        results.append((start, i - 1, count, avg_descent_rate, 40 - avg_arrs, np.nanmax(arrs),
                                       np.nanmin(arrs), np.nanstd(arrs),
                                       np.nanmax(descent_rates), np.nanmin(descent_rates), np.nanstd(descent_rates)))

            # 放回到矩阵中
            if results:
                startend_list.append(results)

    return startend_list

#第二版骤旱识别函数，识别全周期（onset, duration,recovery,termination）
def find_drought_period(all_nc):
    # 获取骤旱开始的时间，结束的时间，持续时长，这里时间用编号代替，后面结合日期list输出日期
    #骤旱判断标准：参考Yuan, 2019和Qi，2024，Journal of Hydrology
    """
    识别骤旱的全周期，包括发展期、持续期、恢复期和终止期。

    参数:
    arrs (list or numpy.array): 输入的数列。

    返回:
    list of dicts: 包含所有骤旱周期的字典列表，每个字典包含发展期、持续期、恢复期和终止期的起止时间和相关特征。
    """
    # 生成一个空
    startend_list = []

    x_size, y_size = all_nc.shape[1], all_nc.shape[2]
    for x in range(x_size):
        for y in range(y_size):
            # print(x,y)
            arrs = all_nc[:, x, y]


            # cycles = []
            development_phase = False
            persistence_phase = False
            recovery_phase = False
            termination_phase = False

            # 临时存储数组
            development_period_arrs = []
            development_rates = []
            persistence_period_arrs = []
            persistence_min = []
            recovery_period_arrs = []
            recovery_rates = []
            termination_period_arrs = []

            # 初始化变量
            development_start = None
            development_end = None
            persistence_start = None
            persistence_end = None
            recovery_start = None
            recovery_end = None
            termination_start = None
            termination_end = None

            if np.sum(~np.isnan(arrs))> 5:
                for i in range(1, len(arrs)):
                    if not development_phase and not persistence_phase and not recovery_phase and not termination_phase and \
                            arrs[i] <= 20:
                        # 开始发展期
                        if (i - 1 >= 0 and arrs[i - 1] >= 40):
                            development_start = i - 1
                            development_phase = True
                        elif i - 2 >= 0 and (arrs[i - 2] >= 40):
                            development_start = i - 2
                            development_phase = True
                        elif i - 3 >= 0 and (arrs[i - 3] >= 40):
                            development_start = i - 3
                            development_phase = True
                        development_end = i

                        development_period_arrs = arrs[development_start:development_end + 1]

                        # 检查发展期的条件, 下降速率和平均下降速率
                        for j in range(1, len(development_period_arrs)):
                            rate = (development_period_arrs[j - 1] - development_period_arrs[j]) / development_period_arrs[
                                j - 1]
                            development_rates.append(rate)
                        if np.nanmean(development_rates) > 0.05 and len(development_period_arrs) <= 4 and development_period_arrs[0]>=40:
                            # 发展期结束，进入持续期
                            persistence_start = development_end
                            persistence_end = development_end
                            persistence_phase = True
                            development_phase = False

                        else:
                            # 发展期不满足条件，重置
                            development_phase = False
                            development_start = None
                            development_end = None
                            development_period_arrs = []
                            development_rates = []


                    elif persistence_phase:  # 持续期、恢复期
                        if arrs[i] <= 20:
                            persistence_min = np.nanmin(arrs[persistence_start:i + 1])
                            if arrs[i] <= persistence_min:
                                persistence_end = i
                                persistence_period_arrs = arrs[persistence_start:i + 1]
                            else:
                                persistence_period_arrs = arrs[persistence_start:persistence_end + 1]
                        elif arrs[i] > 20:
                            if len(persistence_period_arrs) == 0:  # 防止直接从最小值到大于20的情况
                                persistence_end = i - 1
                                persistence_period_arrs = arrs[persistence_start:persistence_end + 1]
                                persistence_min = persistence_period_arrs[0]
                            # 持续期结束，进入恢复期
                            persistence_phase = False
                            recovery_phase = True
                            recovery_start = persistence_end
                            recovery_end = i
                            recovery_period_arrs = arrs[recovery_start:recovery_end + 1]
                            # 检查发展期的条件, 下降速率和平均下降速率
                            for j in range(1, len(recovery_period_arrs)):
                                rate = (recovery_period_arrs[j - 1] - recovery_period_arrs[j]) / \
                                       recovery_period_arrs[j - 1]
                                recovery_rates.append(rate)
                            # 恢复期结束，进入终止期
                            recovery_phase = False
                            termination_phase = True
                            termination_start = recovery_end

                            if arrs[i] >= 40:
                                # 如果恢复期的值直接升到40，则直接中止
                                termination_end = recovery_end
                                termination_period_arrs = arrs[termination_start:termination_end + 1]
                                # 增加一个判断，如果持续期+恢复期时长》4，才记录，小于不记录
                                if (len(persistence_period_arrs) + len(recovery_period_arrs)-1) > 4:
                                    startend_list.append((x, y, development_start, development_end, np.nanmean(development_period_arrs),
                                                   np.nanmean(development_rates),np.nanmax(development_rates),
                                                   persistence_start, persistence_end, np.nanmean(persistence_period_arrs),
                                                   persistence_min,
                                                   recovery_start, recovery_end, np.nanmean(recovery_period_arrs), np.nanmean(recovery_rates),
                                                   termination_start, termination_end, np.nanmean(termination_period_arrs)))
                                # 重置状态和当前周期
                                development_phase = False
                                persistence_phase = False
                                recovery_phase = False
                                termination_phase = False

                                # 临时存储数组
                                development_period_arrs = []
                                development_rates = []
                                persistence_period_arrs = []
                                persistence_min = []
                                recovery_period_arrs = []
                                recovery_rates = []
                                termination_period_arrs = []

                                # 初始化变量
                                development_start = None
                                development_end = None
                                persistence_start = None
                                persistence_end = None
                                recovery_start = None
                                recovery_end = None
                                termination_start = None
                                termination_end = None

                    elif termination_phase:  # 终止期
                        if arrs[i] >= 40:
                            # 终止期结束
                            termination_end = i
                            termination_period_arrs = arrs[termination_start:termination_end + 1]
                            termination_phase = False
                            # 保存周期
                            # 增加一个判断，如果持续期+恢复期时长》4，才记录，小于不记录
                            if (len(persistence_period_arrs) + len(recovery_period_arrs)-1) > 4:
                                startend_list.append((x, y, development_start, development_end, np.nanmean(development_period_arrs),
                                                     np.nanmean(development_rates), np.nanmax(development_rates),
                                                     persistence_start, persistence_end, np.nanmean(persistence_period_arrs),
                                                     persistence_min,
                                                     recovery_start, recovery_end, np.nanmean(recovery_period_arrs),
                                                     np.nanmean(recovery_rates),
                                                     termination_start, termination_end, np.nanmean(termination_period_arrs)))
                            # 重置状态和当前周期
                            development_phase = False
                            persistence_phase = False
                            recovery_phase = False
                            termination_phase = False

                            # 临时存储数组
                            development_period_arrs = []
                            development_rates = []
                            persistence_period_arrs = []
                            persistence_min = []
                            recovery_period_arrs = []
                            recovery_rates = []
                            termination_period_arrs = []

                            # 初始化变量
                            development_start = None
                            development_end = None
                            persistence_start = None
                            persistence_end = None
                            recovery_start = None
                            recovery_end = None
                            termination_start = None
                            termination_end = None

                # 处理最后一个可能的周期
                if development_phase or persistence_phase or recovery_phase:
                    # 增加一个判断，如果持续期+恢复期时长》4，才记录，小于不记录
                    if (len(persistence_period_arrs) + len(recovery_period_arrs)-1) > 4:
                        startend_list.append((x, y, development_start, development_end, np.nanmean(development_period_arrs),
                                             np.nanmean(development_rates), np.nanmax(development_rates),
                                             persistence_start, persistence_end, np.nanmean(persistence_period_arrs),
                                             persistence_min,
                                             recovery_start, recovery_end, np.nanmean(recovery_period_arrs), np.nanmean(recovery_rates),
                                             termination_start, termination_end, np.nanmean(termination_period_arrs)))


    return startend_list

#下降速率
def descent_rate(ts_list):
    # 过滤掉 NaN 值
    non_nan_indices = ~np.isnan(ts_list)
    non_nan_values = ts_list[non_nan_indices]

    # 如果非 NaN 值少于两个，则无法计算下降率
    if len(non_nan_values) < 2:
        return np.array([])  # 返回一个空数组

    # 计算相邻非 NaN 值之间的下降率
    descent_rates = []
    for i in range(1, len(non_nan_values)):
        if non_nan_values[i - 1] != 0:
            rate = (non_nan_values[i - 1] - non_nan_values[i]) / (non_nan_values[i - 1])  # 这里实际上是简单的差值，因为分母是1
        else:
            rate =np.nan
        descent_rates.append(rate)

    return np.array(descent_rates)



def descent_magnitude(ts_list):
    """
    计算时间序列中相邻非NaN值之间的下降幅度（绝对差值）

    参数:
        ts_list (np.ndarray): 输入的时间序列（可能包含NaN）

    返回:
        np.ndarray: 下降幅度数组（长度比输入少1），空数组或NaN会被保留
    """
    # 过滤掉NaN值
    non_nan_indices = ~np.isnan(ts_list)
    non_nan_values = ts_list[non_nan_indices]

    # 如果非NaN值少于2个，无法计算下降幅度
    if len(non_nan_values) < 2:
        return np.array([])

    # 计算相邻非NaN值之间的下降幅度（后值 - 前值，因此负值表示下降）
    descent_mags = non_nan_values[1:] - non_nan_values[:-1]

    return descent_mags

#上升速率
def ascent_rate(ts_list):
    # 过滤掉 NaN 值
    non_nan_indices = ~np.isnan(ts_list)
    non_nan_values = ts_list[non_nan_indices]

    # 如果非 NaN 值少于两个，则无法计算下降率
    if len(non_nan_values) < 2:
        return np.array([])  # 返回一个空数组

    # 计算相邻非 NaN 值之间的下降率
    ascent_rates = []
    for i in range(1, len(non_nan_values)):
        if non_nan_values[i - 1] != 0:
            rate = (-non_nan_values[i - 1] + non_nan_values[i]) / (non_nan_values[i - 1])  # 这里实际上是简单的差值，因为分母是1
        else:
            rate =np.nan
        ascent_rates.append(rate)

    return np.array(ascent_rates)


def safe_nanmin(data):
    if len(data) == 0 or np.all(np.isnan(data)):
        return np.nan  # 或者返回一个默认值
    return np.nanmin(data)

def safe_nanmean(data):
    if len(data) == 0 or np.all(np.isnan(data)):
        return np.nan  # 或者返回一个默认值
    return np.nanmean(data)

def safe_nanmax(data):
    if len(data) == 0 or np.all(np.isnan(data)):
        return np.nan  # 或者返回一个默认值
    return np.nanmax(data)

#判断是否为植被区过大，尝试分块处理
def process_chunk(chunk):
    # 对数据块进行处理
    chunk['in_vegchina'] = chunk.apply(
        lambda row: DroughtEvents.point_is_vegetation(row['Longitude'], row['Latitude']),
        axis=1
    )
    return chunk[chunk['in_vegchina']]


def parallel_process(df, chunk_size=1000):
    # 分块处理
    num_processes = cpu_count()
    chunks = np.array_split(df, num_processes)

    with Pool(num_processes) as pool:
        processed_chunks = pool.map(process_chunk, chunks)

    return pd.concat(processed_chunks)

# 主程序
if __name__ == '__main__':

    #循环读取一年的数据，计算侯，并输出为nc
    # SMdepths = ['SM000010','SM010040', 'SM040100', 'SM100200', 'SM000005']#

    # for sm in SMdepths:
    #     # print(sm)
    #
    #     for Year in range(2015,2024):
    #
    #         # 输出栅格文件夹
    #         output_path = r'Q:\CLDAS\results\pentad'
    #         day_ranges = day_range(str(Year) + '0101', str(Year) + '1231')
    #
    #         # 处理流程
    #
    #         #使用干旱指数运算的那种方法，有点容易逻辑错误，后修改为使用列表
    #         # count = 0
    #         # all_nc = np.full(shape=(1040, 1600), fill_value=np.nan)
    #         # temp = []
    #         # for date in day_ranges:
    #         #
    #         #     day = date.strftime('%Y%m%d')
    #         #     data_path = os.path.join(input_path,day)
    #         #     os.chdir(data_path)
    #         #
    #         #     # 修改通配符
    #         #     ncs = glob.glob('*_RT*DAY*-{}*.nc'.format(sm))  # SM000010，SM010040，SM040100，SM100200，SM000005
    #         #
    #         #     nc_path = os.path.join(data_path, ncs[0])
    #         #     dicts_nc = read_nc(nc_path)
    #         #
    #         #     temp.append(dicts_nc['SOILLIQ'][602,708])
    #         #     # plt.contour(dicts_nc['LON'], dicts_nc['LAT'], dicts_nc['SOILLIQ'],levels=20, cmap='coolwarm')
    #         #     #
    #         #     # plt.title(day)
    #         #     # plt.colorbar(label='Soil Moisture (cm3/cm3)')
    #         #     # plt.show()
    #         #
    #         #     all_nc = np.append(all_nc,dicts_nc['SOILLIQ'])
    #         #     all_nc = np.resize(all_nc, (count + 2, 1040, 1600))
    #         #     count += 1
    #         #     print(nc_path)
    #
    #         all_nc_data = []
    #         for date in day_ranges:
    #             day = date.strftime('%Y%m%d')
    #
    #             if Year < 2021:
    #                 # 输入nc文件文件夹
    #                 input_path = r'Z:\气候中心数据\气候中心补充数据-2022.8.26\CLDAS'
    #                 file_name = '*DAY*_{}*{}.nc'.format(sm,day)
    #                 data_path = os.path.join(input_path, str(Year), day[4:6])
    #
    #             else:
    #                 # 输入nc文件文件夹
    #                 input_path = r'W:\CLDAS\2020-2023'
    #                 file_name = '*_NRT*DAY*-{}-{}*.nc'.format(sm,day)
    #                 data_path = os.path.join(input_path,str(Year), day)
    #
    #             # 查找并读取 NetCDF 文件
    #             ncs = glob.glob(os.path.join(data_path, file_name))  # 使用完整路径
    #
    #             if ncs:  # 如果 ncs 列表不为空
    #                 nc_path = ncs[0]  # 获取第一个匹配的文件路径
    #                 try:
    #                     if Year <2021:
    #                         array_nc = read_nc(nc_path, variable_name='{}_AVG'.format(sm))
    #                     else:
    #                         array_nc = read_nc(nc_path, variable_name='SOILLIQ')
    #                     # 将当天的 SOILLIQ 数据添加到列表中
    #                     all_nc_data.append(array_nc)
    #                     print(nc_path)
    #                 except Exception as e:
    #                     print(f"Error reading {nc_path}: {e}")
    #                     # 如果读取数据时发生错误，也用一个全 nan 的数组填充
    #                     shape = (1040,1600)  # 这里需要您根据实际情况设置期望的高度和宽度
    #                     all_nc_data.append(np.full(shape, np.nan))
    #             else:
    #                 # 如果没有找到任何匹配的 NetCDF 文件，用一个全 nan 的数组填充
    #                 # 这里需要您知道期望的数据三维形状，例如 (time_steps, height, width)
    #                 # 假设 time_steps 是从其他地方获取的，或者对于每天的数据它是固定的
    #                 shape = (1040,1600)  # 如果每天只有一个时间步长
    #                 # 如果有多个时间步长，您可能需要根据实际情况调整这个形状
    #                 # 例如：shape = (number_of_time_steps, expected_height, expected_width)
    #                 all_nc_data.append(np.full(shape, np.nan))
    #                 print(f"No data found for {day}, filling with NaNs.")
    #
    #
    #         # 将列表转换为 NumPy 数组（现在是正确的三维形状）
    #         all_nc = np.array(all_nc_data)
    #
    #         # 计算每个五日时段的平均RZSM
    #         period_means = meanhou(all_nc, Year)
    #
    #         #输出为nc
    #         for n in range(73):
    #             array_to_nc(period_means[n,:,:], output_path, f'{sm:}_{Year:04d}{n+1:02d}')


    # #基于上面的，计算0-100的土壤水分，并输出nc
    # for Year in range(2015, 2024):
    #
    #     # 输出栅格文件夹
    #     output_path = r'Q:\CLDAS\results\pentad\SM000100'
    #     day_ranges = day_range(str(Year) + '0101', str(Year) + '1231')
    #
    #     # 处理流程
    #
    #     all_nc_data = []
    #     for date in day_ranges:
    #         day = date.strftime('%Y%m%d')
    #
    #         if Year < 2021:
    #             # 输入nc文件文件夹
    #             input_path = r'Z:\气候中心数据\气候中心补充数据-2022.8.26\CLDAS'
    #             file_name = '*DAY*_SM*{}.nc'.format(day)
    #             data_path = os.path.join(input_path, str(Year), day[4:6])
    #
    #         else:
    #             # 输入nc文件文件夹
    #             input_path = r'W:\CLDAS\2020-2023'
    #             file_name = '*_NRT*DAY*-SM*-{}*.nc'.format(day)
    #             data_path = os.path.join(input_path, str(Year), day)
    #
    #         # 查找并读取 NetCDF 文件
    #         ncs = glob.glob(os.path.join(data_path, file_name))  # 使用完整路径
    #
    #         if ncs:  # 如果 ncs 列表不为空
    #             for nc in ncs:
    #
    #                 if SMdepths[0] in nc:
    #                     nc_path = nc  # 获取第一个匹配的文件路径
    #                     print(nc_path)
    #                     try:
    #                         if Year < 2021:
    #                             array_nc1 = read_nc(nc_path, variable_name='{}_AVG'.format(SMdepths[0]))
    #                         else:
    #                             array_nc1 = read_nc(nc_path, variable_name='SOILLIQ')
    #                         # 将当天的 SOILLIQ 数据添加到列表中
    #
    #                     except Exception as e:
    #                         print(f"Error reading {nc_path}: {e}")
    #                         # 如果读取数据时发生错误，也用一个全 nan 的数组填充
    #                         shape = (1040, 1600)  # 这里需要您根据实际情况设置期望的高度和宽度
    #                         array_nc1 = np.full(shape, np.nan)
    #                 if SMdepths[1] in nc:
    #                     nc_path = nc  # 获取第一个匹配的文件路径
    #                     print(nc_path)
    #                     try:
    #                         if Year < 2021:
    #                             array_nc2 = read_nc(nc_path, variable_name='{}_AVG'.format(SMdepths[1]))
    #                         else:
    #                             array_nc2 = read_nc(nc_path, variable_name='SOILLIQ')
    #                         # 将当天的 SOILLIQ 数据添加到列表中
    #
    #                     except Exception as e:
    #                         print(f"Error reading {nc_path}: {e}")
    #                         # 如果读取数据时发生错误，也用一个全 nan 的数组填充
    #                         shape = (1040, 1600)  # 这里需要您根据实际情况设置期望的高度和宽度
    #                         array_nc2 = np.full(shape, np.nan)
    #                 if SMdepths[2] in nc:
    #                     nc_path = nc  # 获取第一个匹配的文件路径
    #                     print(nc_path)
    #                     try:
    #                         if Year < 2021:
    #                             array_nc3 = read_nc(nc_path, variable_name='{}_AVG'.format(SMdepths[2]))
    #                         else:
    #                             array_nc3 = read_nc(nc_path, variable_name='SOILLIQ')
    #                         # 将当天的 SOILLIQ 数据添加到列表中
    #
    #                     except Exception as e:
    #                         print(f"Error reading {nc_path}: {e}")
    #                         # 如果读取数据时发生错误，也用一个全 nan 的数组填充
    #                         shape = (1040, 1600)  # 这里需要您根据实际情况设置期望的高度和宽度
    #                         array_nc3 = np.full(shape, np.nan)
    #             #直接用平均
    #             # array_nc = (array_nc1 + array_nc2  + array_nc3) / 3
    #             #通过厚度转化
    #             array_nc = (array_nc1*10 + array_nc2*30 + array_nc3*60) / 100
    #             all_nc_data.append(array_nc)
    #
    #         else:
    #             # 如果没有找到任何匹配的 NetCDF 文件，用一个全 nan 的数组填充
    #             # 这里需要您知道期望的数据三维形状，例如 (time_steps, height, width)
    #             # 假设 time_steps 是从其他地方获取的，或者对于每天的数据它是固定的
    #             shape = (1040, 1600)  # 如果每天只有一个时间步长
    #             # 如果有多个时间步长，您可能需要根据实际情况调整这个形状
    #             # 例如：shape = (number_of_time_steps, expected_height, expected_width)
    #             all_nc_data.append(np.full(shape, np.nan))
    #             print(f"No data found for {day}, filling with NaNs.")
    #
    #     # 将列表转换为 NumPy 数组（现在是正确的三维形状）
    #     all_nc = np.array(all_nc_data)
    #
    #     # 计算每个五日时段的平均RZSM
    #     period_means = meanhou(all_nc, Year)
    #
    #     # 输出为nc
    #     for n in range(73):
    #         array_to_nc(period_means[n, :, :], output_path, f'SM000100_{Year:04d}{n+1:02d}')
    #
    #     print('{}数据已计算完成！'.format(Year))
    #
    #
    # #基于多年的侯数据，计算分位数
    # #
    # # 输入输出栅格文件夹
    # output_path = r'Q:\CLDAS\results\pentad\SM000100_P'
    # input_path = r'Q:\CLDAS\results\pentad\SM000100'
    # all_nc_data =[]
    #
    # for Year in range(2015, 2024):
    #     for hou in range(73):
    #         file_name = f'SM000100_{Year:04d}{hou+1:02d}.nc'
    #         nc_path = os.path.join(input_path, file_name)
    #         array_nc = read_nc(nc_path, variable_name='data')
    #         print(f'{nc_path}读取完成！')
    #         all_nc_data.append(array_nc)
    # all_nc = np.array(all_nc_data)
    #
    # # # 计算当前时段的百分位数（这里我们计算整个空间范围内的百分位数，可能需要根据实际情况调整）
    # # p20 = calculate_percentiles(all_nc, [20])
    # # p40 = calculate_percentiles(all_nc, [40])
    # #
    # # array_to_nc(p20, output_path, f'SM000100_P20')
    # # array_to_nc(p40, output_path, f'SM000100_P40')
    #
    # #转为历史百分位
    # period_means = convert_arr_percentiles(all_nc)
    #
    #
    # for n in range(657):
    #     Year = n//73+2015
    #     hou = (n%73)+1
    #     # print(f'{Year:04d}{hou:02d}')
    #     array_to_nc(period_means[n, :, :], output_path, f'SM000100_P_{Year:04d}{hou:02d}')


    # ##########################################第一版FD提取，仅包含发展期################################
    # #提取2022年(每年)的骤旱情况##############################
    # # start = datetime.datetime(2022, 4, 30)
    # # end = datetime.datetime(2022, 9, 2)
    # # dates = generate_dates(start, end)
    # # date_list = generate_hou_dates(2022, 0, 73)#hou:25-56
    #
    # Year = 2021
    # all_nc_data=[]
    # for n in range(18,54):#仅仅计算生长季19，55；全部73
    #     nc_path = rf'Q:\CLDAS\results\pentad\SM000100_P\SM000100_P_{Year}{n+1:02d}.nc'
    #     # print(nc_path)
    #     array_nc = read_nc(nc_path, variable_name='data')
    #     all_nc_data.append(array_nc)
    # all_nc = np.array(all_nc_data)
    #
    # drought_list = find_drought_events(all_nc)
    # #
    # # # 绘制某个像元的折线图
    # # plt.plot(date_list, all_nc[:, 467, 956], label='(467, 956)')
    # # plt.plot(date_list, all_nc[:, 463, 846], label='(463, 846)')
    # # plt.plot(date_list, all_nc[:, 503, 733], label='(503, 733)')
    # # plt.plot(date_list, all_nc[:, 416, 796], label='(416, 796)')
    # # plt.plot(date_list, all_nc[:, 527, 951], label='(527, 951)')
    # # plt.plot(date_list, all_nc[:, 458, 737], label='(458, 737)')
    # # plt.plot(date_list, all_nc[:, 433, 899], label='(433, 899)')
    # # # plt.plot(all_nc[:, 908, 482], label='Time Series')
    # # # 绘制第40\20百分位数虚线
    # # plt.axhline(y=40, color='r', linestyle='--', label=f'40th Percentile')
    # # plt.axhline(y=20, color='g', linestyle='--', label=f'20th Percentile')
    # #
    # # # 添加标题和标签
    # # plt.title('Time Series with Percentile Lines')
    # # plt.xlabel('Time Index')
    # # plt.ylabel('Value')
    # #
    # # # 显示图例
    # # plt.legend()
    # #
    # # # 设置X轴刻度标签的旋转角度为60度
    # # plt.xticks(rotation=60)
    # #
    # # # 显示图表
    # # plt.show()
    # #
    # # plt.contourf(all_nc[-1,:,:], levels=10, vmin=0, vmax=100, cmap='viridis')
    # #
    # # plt.plot(808, 422,"go")  # 绘制绿色点
    # # plt.text(808, 422,"A1(%5.1fW, %3.1fN)" % (908,482))
    # #
    # # plt.plot(908, 452, "go")  # 绘制绿色点
    # # plt.text(908, 452, "A1(%5.1fW, %3.1fN)" % (708, 482))
    # #
    # # plt.colorbar()
    # #
    # # plt.show()
    #
    #
    # #获取骤旱开始的时间，结束的时间，这里时间用编号代替，后面结合日期list输出日期
    # #写入列表
    # output_csv = rf'Q:\CLDAS\results\pentad\FD{Year}_18_54.txt'#Q:\CLDAS\results\pentad\FD{Year}_0_73.txt
    # with open(output_csv, mode='a+', newline='') as file:
    #     writer = csv.writer(file)
    #     # 写入当前年份的数据到CSV
    #     for data in drought_list:
    #
    #         writer.writerow([data])
    # #需要手动去掉‘’
    #
    # #仅保留中国境内植被的干旱事件点,替换经纬度，日期，加入真实土壤水分均值、下降速率、最大值、最小值、标准差、……
    # for Year in [2021,2023,2022,2020]:
    #     # 1.读取存储干旱事件的txt
    #     file_path = rf'Q:\CLDAS\results\pentad\FD{Year}_18_54.txt'  # Q:\CLDAS\results\pentad\FD{Year}_0_73.txt
    #     drought_list = []
    #     with open(file_path, 'r', encoding='utf-8') as file:
    #         for line in file:
    #             data = ast.literal_eval(line)
    #             # print(data)
    #             drought_list.append(data)
    #
    #     # lon = read_nc('W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc', variable_name ='LON')
    #     # lat = read_nc('W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc', variable_name ='LAT')
    #     lon = read_nc(
    #         'O:\\cldas\\202201-03\\20220101\\Z_NAFP_C_BABJ_20220104000839_P_CLDAS_NRT_ASI_0P0625_DAY-SM040100-2022010100.nc',
    #         variable_name='LON')
    #     lat = read_nc(
    #         'O:\\cldas\\202201-03\\20220101\\Z_NAFP_C_BABJ_20220104000839_P_CLDAS_NRT_ASI_0P0625_DAY-SM040100-2022010100.nc',
    #         variable_name='LAT')
    #     dates = generate_hou_dates(Year,18, 54)
    #     all_nc_data1 = []
    #     for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
    #         nc_path1 = rf'Q:\CLDAS\results\pentad\SM000100\SM000100_{Year}{n+1:02d}.nc'
    #         # print(nc_path)
    #         array_nc1 = read_nc(nc_path1, variable_name='data')
    #         all_nc_data1.append(array_nc1)
    #     all_nc1 = np.array(all_nc_data1)
    #
    #     results =[]
    #     for n in drought_list:
    #         for m in range(int(len(n)/2)):
    #             Latitude = lat[n[2*m][0]]
    #             Longitude = lon[n[2 * m][1]]
    #             # 仅保留植被区域的点
    #             if DroughtEvents.point_is_vegetation(Longitude, Latitude):
    #                 start_day = dates[n[2*m + 1][0]]
    #                 end_day = dates[n[2*m + 1][1]]+ datetime.timedelta(days=5)
    #                 duration = n[2*m + 1][2]*5+5
    #                 Descent_Rate = n[2*m + 1][3]
    #                 Intensity = n[2*m + 1][4]
    #                 SMPmax = n[2*m + 1][5]
    #                 SMPmin  = n[2*m + 1][6]
    #                 SMPstd  = n[2*m + 1][7]
    #                 Descent_Rate_max = n[2 * m + 1][8]
    #                 Descent_Rate_min = n[2 * m + 1][9]
    #                 Descent_Rate_std = n[2 * m + 1][10]
    #
    #                 Soil_Moistures = all_nc1[n[2*m + 1][0]:n[2*m + 1][1],n[2 * m][0],n[2*m][1]]
    #                 SMmean = np.nanmean(Soil_Moistures)
    #                 SMmax = np.nanmax(Soil_Moistures)
    #                 SMmin = np.nanmin(Soil_Moistures)
    #                 SMstd  = np.nanstd(Soil_Moistures)
    #
    #                 DRs = descent_rate(all_nc1[n[2*m + 1][0]:n[2*m + 1][1],n[2 * m][0],n[2*m][1]])
    #                 DRmean = np.nanmean(DRs)
    #                 DRmax = np.nanmax(DRs)
    #                 DRmin = np.nanmin(DRs)
    #                 DRstd = np.nanstd(DRs)
    #                 results.append((Longitude,Latitude,start_day,end_day,duration, Descent_Rate, Intensity, SMPmax,
    #                                 SMPmin, SMPstd, Descent_Rate_max, Descent_Rate_min, Descent_Rate_std, SMmean,  SMmax,
    #                                 SMmin, SMstd, DRmean, DRmax, DRmin, DRstd))
    #
    #     # 定义列名
    #     column_names = [
    #         'Longitude', 'Latitude', 'Start_Day', 'End_Day', 'Duration', 'Descent_Rate', 'Intensity',
    #         'SMPmax', 'SMPmin', 'SMPstd', 'DRPmax', 'DRPmin', 'DRPstd',
    #         'SMmean', 'SMmax', 'SMmin', 'SMstd', 'DRmean', 'DRmax', 'DRmin', 'DRstd'
    #     ]
    #
    #     # 将结果写入 CSV 文件
    #     csv_file_path = rf'Q:\CLDAS\results\pentad\FD_ChinaVeg{Year}_18_54.csv'
    #     with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
    #         csvwriter = csv.writer(csvfile)
    #         # 写入列名
    #         csvwriter.writerow(column_names)
    #         # 写入数据
    #         for row in results:
    #             csvwriter.writerow(row)
    #
    #     print(f"Results have been written to {csv_file_path}")
    #
    # #仅保留植被区域的点
    # # Year = 2023
    #
    # # 1.读取存储干旱事件的txt
    # # file_path = rf'Q:\CLDAS\results\pentad\FD_ChinaVeg{Year}_0_73.csv'
    # # drought_df = pd.read_csv(file_path)
    #
    # # #自定义一个函数来处理每一行
    # # def filter_row(row):
    # #     return DroughtEvents.point_is_vegetation(row['Longitude'], row['Latitude'])
    # #
    # # filtered_df = drought_df[drought_df.apply(filter_row, axis=1)]
    # #
    # # output_csv1 = rf'Q:\CLDAS\results\pentad\FD_ChinaVeg{Year}_0_73.csv'
    # # filtered_df.to_csv(output_csv1, index=False)  # 不写入行索引和列名（如果原始文件也没有）
    #
    #
    # #CLDAS结果输出tif
    # # Year = 2021
    # #
    # # # 1.读取存储干旱事件的txt
    # # file_path = rf'Q:\CLDAS\results\pentad\FD{Year}_18_54.txt'#Q:\CLDAS\results\pentad\FD{Year}_0_73.txt
    # # drought_list = []
    # # with open(file_path, 'r', encoding='utf-8') as file:
    # #     for line in file:
    # #         data = ast.literal_eval(line)
    # #         # print(data)
    # #         drought_list.append(data)
    # #
    # # #基于统计的干旱点位，统计骤旱发生次数
    # # count_arr = np.full(shape=(1040, 1600), fill_value=0)
    # # for n in drought_list:
    # #     count_arr[n[0][0],n[0][1]] = len(n)/2
    # #
    # #
    # # #计算骤旱烈度
    # # intensity_arr = np.full(shape=(1040, 1600), fill_value=0)
    # # for n in drought_list:
    # #     mean = 0
    # #     for m in range(int(len(n)/2)):
    # #         start_day = n[2*m + 1][0]
    # #         end_day = n[2*m + 1][1]
    # #         temp = np.nanmean(all_nc[start_day:end_day,n[2*m][0],n[2*m][1]])
    # #         mean += temp
    # #         # print(mean)
    # #
    # #     intensity_arr[n[0][0],n[0][1]] = 40.0-(mean/(len(n)/2))#40-土壤水分分位数的均值
    # #
    # # # 计算骤旱持续时间
    # # duration_arr = np.full(shape=(1040, 1600), fill_value=0)
    # # for n in drought_list:
    # #     duration = 0
    # #     for m in range(int(len(n) / 2)):
    # #         duration += n[2 * m + 1][2]
    # #         # print(mean)
    # #
    # #         duration_arr[n[0][0], n[0][1]] = duration
    # #
    # # #将结果输出为tif
    # # lon = read_nc('W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc', variable_name ='LON')
    # # lat = read_nc(
    # #     'W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc',
    # #     variable_name='LAT')
    # #
    # # out_path = r'Q:\CLDAS\results\pentad'
    # # to_tif(count_arr, lon, lat, out_path, base_file_name=f'output_count{Year}')
    # # to_tif(intensity_arr, lon, lat, out_path, base_file_name=f'output_intensity{Year}')
    # # to_tif(duration_arr, lon, lat, out_path, base_file_name=f'output_duration{Year}')
    #
    # #增加了属性列，进行合并
    # # tif_path1 = r'Q:\FY-4A\2020-2023V6\POI'
    # # tif_path2 = r'Q:\CLDAS\results\pentad'
    # # for Year in [2021,2022,2023]:
    # #     file_path1 = os.path.join(tif_path1,f'QuFD_China{Year}.csv')
    # #     file_path2 = os.path.join(tif_path2, f'FD_ChinaVeg{Year}_0_73.csv')
    # #
    # #     df1 = pd.read_csv(file_path1, parse_dates=['StartDay', 'EndDay'])
    # #     df2 = pd.read_csv(file_path2, parse_dates=['StartDay', 'EndDay']).drop(['Descent_Rate','Intensity', 'Soil Moisture'], axis=1)
    # #     print(df1.shape,df2.shape)
    # #
    # #     df = pd.merge(df1,df2,on=['Longitude', 'Latitude', 'StartDay', 'EndDay', 'Duration'])
    # #
    # #     df.to_csv(os.path.join(tif_path1,'temp',f'QuFD_China{Year}.csv'), index=False)

    ##########################################第二版FD提取，包含全周期################################

    for Year in [2023,2022,2020]:
        all_nc_data = []
        for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
            nc_path = rf'Q:\CLDAS\results\pentad\SM000100_P\SM000100_P_{Year}{n+1:02d}.nc'
            # print(nc_path)
            array_nc = read_nc(nc_path, variable_name='data')
            all_nc_data.append(array_nc)
        all_nc = np.array(all_nc_data)

        drought_list = find_drought_period(all_nc)

        # plt.plot(range(36),all_nc[:,0, 635], label='(467, 956)')
        # plt.show()

        # 获取骤旱开始的时间，结束的时间，这里时间用编号代替，后面结合日期list输出日期
        # 写入列表
        output_csv = rf'Q:\CLDAS\results\pentad\FDPeriod{Year}_18_54.txt'  # Q:\CLDAS\results\pentad\FD{Year}_0_73.txt
        with open(output_csv, mode='a+', newline='') as file:
            writer = csv.writer(file)
            # 写入当前年份的数据到CSV
            for data in drought_list:
                writer.writerow([data])
        # 需要手动去掉‘’,替换none，nan，空格等



    #改用csv，加快处理速度
    # 仅保留中国境内植被的干旱事件点,替换经纬度，日期，加入真实土壤水分均值、下降速率、最大值、最小值、标准差、……
    for Year in [2021,2023, 2022, 2020]:#, 2021,2023, 2022, 2020
        # 1.读取存储干旱事件的txt
        file_path = rf'Q:\CLDAS\results\pentad\FDPeriod{Year}_18_54.txt'
        drought_list = pd.read_csv(file_path,encoding='utf-8',header=None)

        # 定义列名
        drought_list.columns =['lat_x', 'lon_y','development_start',  'development_end',
                               'development_SMPmean','development_DRPmean','development_DRPmax',
                               'duration_start' ,'duration_end' ,'duration_SMPmean','duration_SMPmin',
                               'recovery_start','recovery_end','recovery_SMPmean','recovery_DRPmean',
                               'termination_start' ,'termination_end','termination_SMPmean']

        drought_list = drought_list.replace(999999,None)
        # drought_list[['duration_start' ,'duration_end',
        #               'recovery_start','recovery_end',
        #               'termination_start' ,'termination_end']] \
        #     = drought_list_vegchina[['duration_start' ,'duration_end',
        #               'recovery_start','recovery_end',
        #               'termination_start' ,'termination_end']].apply(pd.to_numeric, errors='coerce').astype('Int64')

        # lon = read_nc('W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc', variable_name ='LON')
        # lat = read_nc('W:\\CLDAS\\2020-2023\\2023\\20231231\\Z_NAFP_C_BABJ_20240103000830_P_CLDAS_NRT_ASI_0P0625_DAY-SM000005-2023123100.nc', variable_name ='LAT')
        lon = read_nc(
            'O:\\cldas\\202201-03\\20220101\\Z_NAFP_C_BABJ_20220104000839_P_CLDAS_NRT_ASI_0P0625_DAY-SM040100-2022010100.nc',
            variable_name='LON')
        lat = read_nc(
            'O:\\cldas\\202201-03\\20220101\\Z_NAFP_C_BABJ_20220104000839_P_CLDAS_NRT_ASI_0P0625_DAY-SM040100-2022010100.nc',
            variable_name='LAT')
        dates = generate_hou_dates(Year, 18, 54)
        all_nc_data1 = []
        for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
            nc_path1 = rf'Q:\CLDAS\results\pentad\SM000100\SM000100_{Year}{n+1:02d}.nc'
            # print(nc_path)
            array_nc1 = read_nc(nc_path1, variable_name='data')
            all_nc_data1.append(array_nc1)
        all_nc1 = np.array(all_nc_data1)

        #开始处理列经纬度、日期
        drought_list['Latitude'] = drought_list['lat_x'].apply(lambda x: lat[x])
        drought_list['Longitude'] = drought_list['lon_y'].apply(lambda x: lon[x])
        #仅保留中国境内植被数据
        #预筛
        # 中国的经纬度范围
        # 矢量化判断
        in_china = (drought_list['Longitude'].between(71, 137)) &  (drought_list['Latitude'].between(17, 55))

        # 添加新列
        drought_list['in_china'] = in_china
        # 筛选行
        drought_list_china = drought_list[drought_list['in_china']]

        #植被区
        # start_time = time.time()
        # drought_list_china['in_vegchina'] = drought_list_china.apply(lambda row: DroughtEvents.point_is_vegetation(row['Longitude'], row['Latitude']), axis=1)
        # drought_list_vegchina = drought_list_china[drought_list_china['in_vegchina']]
        # end_time = time.time()
        # t = end_time - start_time
        # print("所有指数计算完成，耗时: {:.0f}分{:.0f}秒".format(t // 60, t % 60))

        # ###分块处理

        # 处理数据
        start_time = time.time()
        drought_list_vegchina = parallel_process(drought_list_china)
        end_time = time.time()
        t = end_time - start_time

        print("耗时: {:.0f}分{:.0f}秒".format(t // 60, t % 60))


        #替代日期，*******注意这里是采用侯来提取时间，即侯的第一天（与前一版本不一样），后续以Dn来做结束日需要加5天差值
        drought_list_vegchina['D1'] = drought_list_vegchina['development_start'].apply(lambda x: dates[int(x)] if pd.notna(x) else None)
        drought_list_vegchina['D2'] = drought_list_vegchina['development_end'].apply(lambda x: dates[int(x)] if pd.notna(x) else None)
        drought_list_vegchina['D3'] = drought_list_vegchina['duration_end'].apply(lambda x: dates[int(x)] if pd.notna(x) else None)
        drought_list_vegchina['D4'] = drought_list_vegchina['recovery_end'].apply(lambda x: dates[int(x)] if pd.notna(x) else None)
        drought_list_vegchina['D5'] = drought_list_vegchina['termination_end'].apply(lambda x: dates[int(x)] if pd.notna(x) else None)

        # Soil_Moistures = all_nc1[n[2 * m + 1][0]:n[2 * m + 1][1], n[2 * m][0], n[2 * m][1]]
        #提取土壤水分的均值
        #发展期的均值
        drought_list_vegchina['de_SM'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmean(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最小值
        drought_list_vegchina['de_SMmin'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmin(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最大值
        drought_list_vegchina['de_SMmax'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmax(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #下降率均值
        drought_list_vegchina['de_SMDR'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmean(descent_rate(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #下降率最大值descent_rate
        drought_list_vegchina['de_SMDRmax'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmax(descent_rate(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最小值descent_rate
        drought_list_vegchina['de_SMDRmin'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmin(descent_rate(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #持续期
        #均值
        drought_list_vegchina['du_SM'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmean(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最小值
        drought_list_vegchina['du_SMmin'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmin(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list_vegchina['du_SMmax'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmax(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #下降均值
        drought_list_vegchina['du_SMDR'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmean(descent_rate(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降最大值
        drought_list_vegchina['du_SMDRmax'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmax(descent_rate(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降最小值
        drought_list_vegchina['du_SMDRmin'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmin(descent_rate(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #恢复期
        #均值
        drought_list_vegchina['re_SM'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmean(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list_vegchina['re_SMmax'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmax(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最xiao值
        drought_list_vegchina['re_SMmin'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmin(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #下降率均值
        drought_list_vegchina['re_SMDR'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmean(descent_rate(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最小值
        drought_list_vegchina['re_SMDRmin'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmin(descent_rate(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最da值
        drought_list_vegchina['re_SMDRmax'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmax(descent_rate(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #终止期
        #均值
        drought_list_vegchina['te_SM'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmean(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # da值
        drought_list_vegchina['te_SMmax'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmax(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # xiao值
        drought_list_vegchina['te_SMmin'] = drought_list_vegchina.apply(
            lambda row: (
                np.nanmin(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #下降率均值
        drought_list_vegchina['te_SMDR'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmean(descent_rate(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 下降率最小值
        drought_list_vegchina['te_SMDRmin'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmin(descent_rate(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最da值
        drought_list_vegchina['te_SMDRmax'] = drought_list_vegchina.apply(
            lambda row: (
                safe_nanmax(descent_rate(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 将结果写入 CSV 文件
        csv_file_path = rf'Q:\CLDAS\results\pentad\FDPeriod_ChinaVeg{Year}_18_54.csv'
        drought_list_vegchina.to_csv(csv_file_path, index=False, encoding='utf_8_sig', sep=',')

        print(f"Results have been written to {csv_file_path}")




    # #有增加的列（属性）和提取指数值的csv合并
    #
    Years =  [2023,2021,2022,2020]
    for Year in Years:
        file_path1 = rf'Q:\CLDAS\results\pentad\FDPeriod_ChinaVeg{Year}_18_54.csv'
        file_path2 = rf'Q:\FY-4A\2020-2023V6\POI\新版V1\FDPeriod_ChinaVeg{Year}.csv'
        df1 = pd.read_csv(file_path1,encoding='utf-8')
        df2 = pd.read_csv(file_path2, encoding='utf-8').iloc[:,42:]

        print(df1.shape)
        print(df2.shape)
        print(df2.columns[0])

        result = pd.concat([df1, df2], axis=1)

        result.to_csv(rf'E:\FDPeriod_ChinaVeg{Year}.csv',index=False)

        csv1 = rf'E:\FDPeriod_ChinaVeg{Year}.csv'
        csv2 = rf'Q:\FY-4A\2020-2023V6\POI\新版V1\VegQuFDPeriod_ChinaVeg{Year}.csv'

        df3 = pd.read_csv(csv1, encoding='utf-8')
        df4 = pd.read_csv(csv2, encoding='utf-8').iloc[:, 786:]

        print(df3.shape)
        print(df4.shape)
        print(df4.columns[0])

        result = pd.concat([df3, df4], axis=1)

        result.to_csv(rf'E:\VegQuFDPeriod_ChinaVeg{Year}.csv', index=False)



    # 循环读取一年的数据，计算侯，并输出为nc(TEMP\SHU\PRS,求VPD)
    for Year in range(2020, 2024):

        # 输出栅格文件夹
        output_path = r'Q:\CLDAS\results\pentad\VPD_avg'
        day_ranges = day_range(str(Year) + '0101', str(Year) + '1231')

        # 处理流程

        all_nc_data = []
        for date in day_ranges:
            day = date.strftime('%Y%m%d')

            if Year < 2020:
                # 输入nc文件文件夹
                input_path = r'U:\气候中心数据\气候中心补充数据-2022.8.26\CLDAS'
                file_name = '*DAY*_SM*{}.nc'.format(day)
                data_path = os.path.join(input_path, str(Year), day[4:6])

            else:
                # 输入nc文件文件夹
                input_path = r'V:\CLDAS\2020-2023'
                file_name = '*_NRT*DAY*-*-{}*.nc'.format(day)
                data_path = os.path.join(input_path, str(Year), day)

            # Initialize variables for each day
            array_nc1 = None  # Temperature
            array_nc2 = None  # Specific humidity
            array_nc3 = None  # Pressure

            # 查找并读取 NetCDF 文件
            ncs = glob.glob(os.path.join(data_path, file_name))  # 使用完整路径

            if ncs:  # 如果 ncs 列表不为空
                for nc in ncs:

                    if 'TMP' in nc:
                        nc_path = nc  # 获取第一个匹配的文件路径
                        print(nc_path)
                        try:
                            # array_nc1 = read_nc(nc_path, variable_name='TAIR_DAY_MAX', Nodata=-999)
                            array_nc1 = read_nc(nc_path, variable_name='TAIR_DAY_AVG', Nodata=-999)
                            # 将当天的 SOILLIQ 数据添加到列表中
                        except Exception as e:
                            print(f"Error reading {nc_path}: {e}")

                    elif 'SHU' in nc:
                        nc_path = nc  # 获取第一个匹配的文件路径
                        print(nc_path)
                        try:
                            # 单位kg/kg
                            array_nc2 = read_nc(nc_path, variable_name='QAIR_DAY_AVG', Nodata=-999)
                            # 将当天的 SOILLIQ 数据添加到列表中
                        except Exception as e:
                            print(f"Error reading {nc_path}: {e}")


                    elif 'PRS' in nc:
                        nc_path = nc  # 获取第一个匹配的文件路径
                        print(nc_path)
                        try:
                            # 气压是 Pa
                            array_nc3 = read_nc(nc_path, variable_name='PAIR_DAY_AVG', Nodata=-999)
                            # 将当天的 SOILLIQ 数据添加到列表中
                        except Exception as e:
                            print(f"Error reading {nc_path}: {e}")

                if array_nc1 is not None and array_nc2 is not None and array_nc3 is not None:

                    # 求vpd
                    # 1. 气压是 Pa，转成 hPa
                    array_nc3 = array_nc3 / 100.0

                    # 2. 温度从K转换为℃−273.15
                    array_nc1 = array_nc1 - 273.15

                    # 3.计算实际水汽压 e (hPa)
                    e = (array_nc3 * array_nc2) / (0.622 + 0.378 * array_nc2)

                    # 4. 饱和水汽压 es (Magnus 公式，T 单位 ℃)
                    es = 6.112 * np.exp((17.67 * array_nc1) / (array_nc1 + 243.5))

                    # 5. VPD (hPa)
                    array_nc = es - e
                    array_nc = array_nc.clip(min=0.0)  # 避免出现极小负值

                    all_nc_data.append(array_nc)

                else:
                    # If any variable is missing, fill with NaN
                    shape = (1040, 1600)  # Adjust to your data dimensions
                    all_nc_data.append(np.full(shape, np.nan))
                    print(f"Missing data for {day}, filling with NaNs1.")
            else:
                # If any variable is missing, fill with NaN
                shape = (1040, 1600)  # Adjust to your data dimensions
                all_nc_data.append(np.full(shape, np.nan))
                print(f"Missing data for {day}, filling with NaNs2.")

        # 将列表转换为 NumPy 数组（现在是正确的三维形状）
        all_nc = np.array(all_nc_data)

        # 计算每个五日时段的平均RZSM
        period_means = meanhou(all_nc, Year)

        # 输出为nc
        for n in range(73):
            array_to_nc(period_means[n, :, :], output_path, f'VPD_{Year:04d}{n+1:02d}')

        print('{}数据已计算完成！'.format(Year))

    #
    # 循环读取一年的数据，计算侯，并输出为nc(TEMP)
    for Year in range(2020, 2024):

        # 输出栅格文件夹
        output_path = r'Q:\CLDAS\results\pentad\TMP'
        day_ranges = day_range(str(Year) + '0101', str(Year) + '1231')

        # 处理流程

        all_nc_data = []
        for date in day_ranges:
            day = date.strftime('%Y%m%d')

            if Year < 2020:
                # 输入nc文件文件夹
                input_path = r'U:\气候中心数据\气候中心补充数据-2022.8.26\CLDAS'
                file_name = '*DAY*_SM*{}.nc'.format(day)
                data_path = os.path.join(input_path, str(Year), day[4:6])

            else:
                # 输入nc文件文件夹
                input_path = r'V:\CLDAS\2020-2023'
                file_name = '*_NRT*DAY-TMP-{}*.nc'.format(day)
                data_path = os.path.join(input_path, str(Year), day)


            # 查找并读取 NetCDF 文件
            ncs = glob.glob(os.path.join(data_path, file_name))  # 使用完整路径

            if ncs:  # 如果 ncs 列表不为空

                nc_path = ncs[-1]  # 获取第一个匹配的文件路径
                # print(nc_path)
                try:
                    array_nc = read_nc(nc_path, variable_name='TAIR_DAY_AVG', Nodata=-999)
                    #温度从K转换为℃−273.15
                    array_nc = array_nc - 273.15
                    # 将当天的 SOILLIQ 数据添加到列表中
                except Exception as e:
                    print(f"Error reading {nc_path}: {e}")
                    shape = (1040, 1600)  # 这里需要您根据实际情况设置期望的高度和宽度
                    array_nc = np.full(shape, np.nan)


                all_nc_data.append(array_nc)


            else:
                # If any variable is missing, fill with NaN
                shape = (1040, 1600)  # Adjust to your data dimensions
                all_nc_data.append(np.full(shape, np.nan))
                print(f"Missing data for {day}, filling with NaNs.")

        # 将列表转换为 NumPy 数组（现在是正确的三维形状）
        all_nc = np.array(all_nc_data)

        # 计算每个五日时段的平均RZSM
        period_means = meanhou(all_nc, Year)

        # 输出为nc
        for n in range(73):
            array_to_nc(period_means[n, :, :], output_path, f'TMP_{Year:04d}{n+1:02d}')

        print('{}数据已计算完成！'.format(Year))


    #提取对应干旱事件内得VPD值
    for Year in [2021,2023, 2022, 2020]:#, 2021,2023, 2022, 2020
        # 1.读取存储干旱事件的txt
        file_path = rf'Q:\CLDAS\results\pentad\FDPeriod_ChinaVeg{Year}_18_54.csv'
        drought_list = pd.read_csv(file_path)

        # 列名
        drought_list.columns
        dates = generate_hou_dates(Year, 18, 54)

        all_nc_data1 = []
        for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
            nc_path1 = rf'Q:\CLDAS\results\pentad\SM000100\SM000100_{Year}{n+1:02d}.nc'
            # print(nc_path)
            array_nc1 = read_nc(nc_path1, variable_name='data')
            all_nc_data1.append(array_nc1)
        all_nc1 = np.array(all_nc_data1)

        all_nc_data2 = []
        for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
            nc_path2 = rf'Q:\CLDAS\results\pentad\VPD\VPD_{Year}{n+1:02d}.nc'
            # print(nc_path)
            array_nc2 = read_nc(nc_path2, variable_name='data')
            all_nc_data2.append(array_nc2)
        all_nc2 = np.array(all_nc_data2)

        all_nc_data3 = []
        for n in range(18, 54):  # 仅仅计算生长季19，55；全部73
            nc_path3 = rf'Q:\CLDAS\results\pentad\TMP\TMP_{Year}{n+1:02d}.nc'
            # print(nc_path)
            array_nc3 = read_nc(nc_path3, variable_name='data')
            all_nc_data3.append(array_nc3)
        all_nc3 = np.array(all_nc_data3)

        # 提取土壤水分的均值
        # 发展期的累计值

        # 下降率均值
        drought_list['de_SMDM'] = drought_list.apply(
            lambda row: (
                safe_nanmean(descent_magnitude(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最大值descent_rate
        drought_list['de_SMDMmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(descent_magnitude(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最小值descent_rate
        drought_list['de_SMDMmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(descent_magnitude(
                    all_nc1[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 持续期
        # 下降均值
        drought_list['du_SMDM'] = drought_list.apply(
            lambda row: (
                safe_nanmean(descent_magnitude(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降最大值
        drought_list['du_SMDMmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(descent_magnitude(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降最小值
        drought_list['du_SMDMmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(descent_magnitude(
                    all_nc1[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 恢复期
        # 下降率均值
        drought_list['re_SMDM'] = drought_list.apply(
            lambda row: (
                safe_nanmean(descent_magnitude(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最小值
        drought_list['re_SMDMmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(descent_magnitude(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最da值
        drought_list['re_SMDMmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(descent_magnitude(
                    all_nc1[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 终止期
        # 下降率均值
        drought_list['te_SMDM'] = drought_list.apply(
            lambda row: (
                safe_nanmean(descent_magnitude(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 下降率最小值
        drought_list['te_SMDMmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(descent_magnitude(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 下降率最da值
        drought_list['te_SMDMmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(descent_magnitude(
                    all_nc1[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )


        #提取VPD水分的均值
        #发展期的均值
        drought_list['de_VPD'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最小值
        drought_list['de_VPDmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最大值
        drought_list['de_VPDmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #上升率均值
        drought_list['de_VPDAR'] = drought_list.apply(
            lambda row: (
                safe_nanmean(ascent_rate(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #上升率最大值descent_rate
        drought_list['de_VPDARmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(ascent_rate(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升率最小值descent_rate
        drought_list['de_VPDARmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(ascent_rate(
                    all_nc2[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #持续期
        #均值
        drought_list['du_VPD'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #最小值
        drought_list['du_VPDmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list['du_VPDmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #上升均值
        drought_list['du_VPDAR'] = drought_list.apply(
            lambda row: (
                safe_nanmean(ascent_rate(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升最大值
        drought_list['du_VPDARmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(ascent_rate(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升最小值
        drought_list['du_VPDARmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(ascent_rate(
                    all_nc2[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #恢复期
        #均值
        drought_list['re_VPD'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list['re_VPDmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最xiao值
        drought_list['re_VPDmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #上升率均值
        drought_list['re_VPDAR'] = drought_list.apply(
            lambda row: (
                safe_nanmean(ascent_rate(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升率最小值
        drought_list['re_VPDARmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(ascent_rate(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升率最da值
        drought_list['re_VPDARmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(ascent_rate(
                    all_nc2[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #终止期
        #均值
        drought_list['te_VPD'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # da值
        drought_list['te_VPDmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # xiao值
        drought_list['te_VPDmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        #上升率均值
        drought_list['te_VPDAR'] = drought_list.apply(
            lambda row: (
                safe_nanmean(ascent_rate(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 上升率最小值
        drought_list['te_VPDARmin'] = drought_list.apply(
            lambda row: (
                safe_nanmin(ascent_rate(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 上升率最da值
        drought_list['te_VPDARmax'] = drought_list.apply(
            lambda row: (
                safe_nanmax(ascent_rate(
                    all_nc2[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                )) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 提取tmp气温的均值
        # 发展期的均值
        drought_list['de_TMP'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc3[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最小值
        drought_list['de_TMPmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc3[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list['de_TMPmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc3[
                    int(row['development_start']):int(row['development_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['development_start']) and
                        pd.notna(row['development_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 持续期
        # 均值
        drought_list['du_TMP'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc3[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最小值
        drought_list['du_TMPmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc3[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list['du_TMPmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc3[
                    int(row['duration_start']):int(row['duration_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['duration_start']) and
                        pd.notna(row['duration_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 恢复期
        # 均值
        drought_list['re_TMP'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc3[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最大值
        drought_list['re_TMPmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc3[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # 最xiao值
        drought_list['re_TMPmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc3[
                    int(row['recovery_start']):int(row['recovery_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['recovery_start']) and
                        pd.notna(row['recovery_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )

        # 终止期
        # 均值
        drought_list['te_TMP'] = drought_list.apply(
            lambda row: (
                np.nanmean(
                    all_nc3[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # da值
        drought_list['te_TMPmax'] = drought_list.apply(
            lambda row: (
                np.nanmax(
                    all_nc3[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )
        # xiao值
        drought_list['te_TMPmin'] = drought_list.apply(
            lambda row: (
                np.nanmin(
                    all_nc3[
                    int(row['termination_start']):int(row['termination_end']) + 1,
                    row['lat_x'],
                    row['lon_y']
                    ]
                ) if (
                        pd.notna(row['termination_start']) and
                        pd.notna(row['termination_end']) and
                        pd.notna(row['lat_x']) and
                        pd.notna(row['lon_y'])
                ) else None
            ),
            axis=1
        )



        # 将结果写入 CSV 文件
        csv_file_path = rf'Q:\CLDAS\results\pentad\FDPeriod_ChinaVeg{Year}_18_54_VpdTmp.csv'
        drought_list.to_csv(csv_file_path, index=False, encoding='utf_8_sig', sep=',')

        print(f"Results have been written to {csv_file_path}")




    # #有增加的列（属性）和提取指数值的csv合并

    for Year in [2023,2021,2022,2020]:
        file_path1 = rf'Q:\CLDAS\results\pentad\FDPeriod_ChinaVeg{Year}_18_54_VpdTmp.csv'
        file_path2 = rf'Q:\FY-4A\2020-2023V6\POI\新版V2\FDPeriod_ChinaVeg{Year}.csv'
        df1 = pd.read_csv(file_path1,encoding='utf-8')
        df2 = pd.read_csv(file_path2, encoding='utf-8').iloc[:,51:]

        print(df1.shape)
        print(df2.shape)
        print(df2.columns[0])

        result = pd.concat([df1, df2], axis=1)

        result.to_csv(rf'Q:\FY-4A\2020-2023V6\POI\FDPeriod_ChinaVeg{Year}.csv',index=False)

        file_path3 = rf'Q:\FY-4A\2020-2023V6\POI\新版V3\VegQuFDPeriod_ChinaVeg{Year}.csv'

        df3 = pd.read_csv(file_path3, encoding='utf-8').iloc[:, 51:]

        print(df3.shape)
        print(df3.columns[0])

        result = pd.concat([df1, df3], axis=1)

        result.to_csv(rf'Q:\FY-4A\2020-2023V6\POI\VegQuFDPeriod_ChinaVeg{Year}.csv', index=False)