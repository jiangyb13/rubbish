import os
os.environ["MOX_SILENT_MODE"] = "1"
os.environ["MOX_FILE_LARGE_FILE_METHOD"] = "1"
# for npu devices bug
os.environ["MA_DETECT_TRAIN_INJECT_CODE"] = "0"
os.environ["MA_NPU_SAMPLE_ROUTINE_DISABLED"] = "true"
os.environ["MA_RUNTIME_INFO_COLLECTION_USER_CONFIG"] = "false"
os.environ["MOX_FILE_LARGE_FILE_PART_SIZE"] = "209715200"
import time
import multiprocessing as mp
import os
import glob
import json
import shutil
import moxing as mox
from tqdm import tqdm
import sys
import argparse
def parse_args():
    parser = argparse.ArgumentParser(description='Arguments For Latent')  
    parser.add_argument('--input_dir', type=str, default="s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/merge_qf_data_split/")
    parser.add_argument('--output_dir', type=str, default="s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/merge_qf_data_split/")
    args = parser.parse_known_args()[0]
    return args
args=parse_args()
def worker(q,idx):
    while True:
        if q.qsize() != 0 :
            obs_dir_path=q.get()
            try:
                print(obs_dir_path)
                obs_output_pth=args.output_dir+"/ocr_jsonl_result/"+os.path.basename(obs_dir_path)
                jsonl_path="/cache/input_jsonl_dir/"+os.path.basename(obs_dir_path)
                output_json_path="/cache/output_jsonl_dir/"+os.path.basename(obs_dir_path)
                cropped_dir="/cache/output_cropped_dir/"
                obs_cropped_pth=obs_output_pth.replace("/ocr_jsonl_result/","/ocr_cropped_result/")
                os.makedirs("/cache/output_jsonl_dir/",exist_ok=True)
                os.makedirs("/cache/output_cropped_dir/",exist_ok=True)
                mox.file.copy_parallel(obs_dir_path,jsonl_path)
                os.system(f"CUDA_VISIBLE_DEVICES={idx} python ocr_pipeline.py --input-jsonl {jsonl_path} --output-jsonl {output_json_path} --cropped-dir {cropped_dir}")
                mox.file.copy_parallel(output_json_path,obs_output_pth)
                mox.file.copy_parallel(cropped_dir,obs_cropped_pth)
            except:
                import traceback
                print(traceback.format_exc())
        else:
            break

if __name__ == '__main__':
    base_path=args.input_dir
    dir_mp4_split=mox.file.glob(base_path+"/*")
    # mox.file.copy_parallel("s3://bucket-gx-temp/01.USERS/g60107125/test_data/ID数据清洗工作/base_data/","/cache/base_data/")
    # mox.file.copy_parallel("s3://bucket-gx-temp/01.USERS/g60107125/models/PaddleOCR","/cache/PaddleOCR")
    idx_node = int(os.getenv("VC_TASK_INDEX",0))
    num_node = int(os.getenv("MA_NUM_HOSTS",1))
    print(idx_node,num_node)
    jsonl_idx_dict={i:[] for i in range(num_node)}
    for index,path in enumerate(dir_mp4_split):
        jsonl_idx_dict[index % num_node].append(path)
    lacal_jsonl_paths=jsonl_idx_dict[idx_node]
    print(lacal_jsonl_paths)
    queue = mp.Queue()
    for i in lacal_jsonl_paths:
        queue.put(i)  
    process_list=[]
    for  i in range(8):
        p=mp.Process(target=worker,args=(queue,i))
        p.start()
        process_list.append(p)
    for pl in process_list:
        pl.join()