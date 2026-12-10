import os

os.environ["MOX_SILENT_MODE"] = "1"
os.environ["MOX_FILE_LARGE_FILE_METHOD"] = "1"
os.environ["MOX_FILE_LARGE_FILE_PART_SIZE"] = "209715200"
import moxing as mox
import pandas as pd
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/台标_no_icon_videos","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/台标v1.0")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/script/TransNetV2-master/cut_shot2","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0/cut_shot")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/script/TransNetV2-master/no_cut_shot2","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0/no_cut_shot")



mox.file.copy_parallel("/home/ma-user/work/g60107125/script/esay_ocr/cropped","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/字幕v1.0")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/has_border/output","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/黑边v1.0")


# mp4_list=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0/no_cut_shot/*")


# data=pd.DataFrame()
# data["abs_raw_path"]=[i.replace("s3://","") for i in mp4_list]
# data.to_parquet("./切镜v2.0_no_cut_shot.parquet")



# mp4_list=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0/cut_shot/*")

# data=pd.DataFrame()
# data["abs_raw_path"]=[i.replace("s3://","") for i in mp4_list]
# data.to_parquet("./切镜v2.0_cut_shot.parquet")


# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/切镜v2.0_cut_shot.parquet","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0_parquet/切镜v2.0_cut_shot.parquet")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/切镜v2.0_no_cut_shot.parquet","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/切镜v2.0_parquet/切镜v2.0_no_cut_shot.parquet")



# mp4_list=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/黑边v1.0/*")

# data=pd.DataFrame()
# data["abs_raw_path"]=[i.replace("s3://","") for i in mp4_list]
# data.to_parquet("./黑边v1.0.parquet")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/黑边v1.0.parquet","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/黑边v1.0_parquet/黑边v1.0.parquet")



# mox.file.copy_parallel("/cache/base_data","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/base_data")



# mp4_list=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/base_data/video_720p_15min_0/*/*/*")
# print(mp4_list)
# mp4_dic={}
# for path in mp4_list:
#     mp4_dic[os.path.basename(path)]=path.replace("s3://","")

# mp4_list2=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/字幕v1.0/*")
# data_list=[]
# abs_raw_path=[]
# for p1 in mp4_list2:
#     p1=p1.replace("s3://","")
#     p2=mp4_dic[os.path.basename(p1)]
#     data_list.append([p1,p2])
#     abs_raw_path.append(p1)
# data=pd.DataFrame()
# data["abs_raw_path"]=abs_raw_path
# data["data_file_list"]=data_list
# data.to_parquet("./字幕v1.0.parquet")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/字幕v1.0.parquet","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/字幕v1.0_parquet/字幕v1.0.parquet")




# mp4_list=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/base_data/video_720p_15min_0/*/*/*")
# mp4_dic={}
# for path in mp4_list:
#     mp4_dic[os.path.basename(path)]=path.replace("s3://","")

# mp4_list2=mox.file.glob("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/台标v1.0/*")
# data_list=[]
# abs_raw_path=[]
# for p1 in mp4_list2:
#     p1=p1.replace("s3://","")
#     p2=mp4_dic[os.path.basename(p1)]
#     data_list.append([p1,p2])
#     abs_raw_path.append(p1)
# data=pd.DataFrame()
# data["abs_raw_path"]=abs_raw_path
# data["data_file_list"]=data_list
# data.to_parquet("./台标v1.0.parquet")
# mox.file.copy_parallel("/home/ma-user/work/g60107125/new_project/icon_det/台标v1.0.parquet","s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/台标v1.0_parquet/台标v1.0.parquet")

mox.file.copy_parallel("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/merge_qf_data_split_result/","/cache/merge_qf_data_split_result")

