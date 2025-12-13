import json 
import pandas as pd
import os
import shutil
from pathlib import Path
import numpy as np
import math


def cross_validation_move_data(iteration_number):
    '''
    divide os dados em validação, treino e teste. 
    
    '''
    
    path = Path(f"{dir}/WEED6C-Dataset")
    
    number_imgs,image_id = 0,0

    for file in path.iterdir():
        if file.suffix == ".jpg":
            number_imgs += 1
    #assert that no image got lost
    assert number_imgs == 1391


 
    data = pd.read_csv("/home/eduardocampos/Soybean/code/_annotations2.csv")
    folder =[data.img_name.unique()[int(math.ceil(((i-1)*(data.img_name.unique().shape[0])/10))):int(math.floor(i*(data.img_name.unique().shape[0])/10))+1] for i in range(1,11)]

    data_train = data[data.img_name.isin(np.concatenate([folder[(iteration_number+c)%10] for c in range(0,6)]))]
    data_valid = data[data.img_name.isin(np.concatenate([folder[(iteration_number+c)%10] for c in range(6,8)]))]
    data_test = data[data.img_name.isin(np.concatenate([folder[(iteration_number+c)%10] for c in range(8,10)]))] 

    #assert that there is no img repeated
    assert data_train[data_train.img_name.isin(data_valid.img_name.unique()).values == True].shape[0] == 0
    assert data_train[data_train.img_name.isin(data_test.img_name.unique()).values == True].shape[0] == 0
    assert data_valid[data_valid.img_name.isin(data_test.img_name.unique()).values == True].shape[0] == 0
    assert data_train.shape[0] + data_valid.shape[0] + data_test.shape[0] == data.shape[0]


    for name,dataset in {"train":data_train,"valid":data_valid,"test":data_test}.items():
        imgs_list = []
        anotations = []   
        dataset.reset_index(inplace=True) 
        image_id = 0
        for index,rows in dataset.iterrows():
            if index == 0:
                new_img = 1 
                image_id += 1          
            else:
                new_img = (dataset.loc[index].img_name != dataset.loc[index-1].img_name)
            if new_img or (index == dataset.shape[0]-1):
                image_id += 1
                if index == 0:
                    if os.path.exists(f"{dir}/WEED6C-Dataset/{dataset.loc[index].img_name}"):
                        shutil.move(f"{dir}/WEED6C-Dataset/{dataset.loc[index].img_name}", f"{dir}/WEED6C-coco_formated/{name}/{dataset.loc[index].img_name}")  
                else:
                    if os.path.exists(f"{dir}/WEED6C-Dataset/{dataset.loc[index-1].img_name}"):
                        shutil.move(f"{dir}/WEED6C-Dataset/{dataset.loc[index-1].img_name}", f"{dir}/WEED6C-coco_formated/{name}/{dataset.loc[index-1].img_name}")
                if index == dataset.shape[0]-1:
                    if os.path.exists(f"{dir}/WEED6C-Dataset/{dataset.loc[index].img_name}"):
                        shutil.move(f"{dir}/WEED6C-Dataset/{dataset.loc[index].img_name}", f"{dir}/WEED6C-coco_formated/{name}/{dataset.loc[index].img_name}")    


            bbox = [rows.p1, rows.p2,rows.p3-rows.p1, rows.p4-rows.p2]
            area = (rows.p3 -rows.p1) * (rows.p4 - rows.p2)


            aux = {
                "id": f"{index}",
                "image_id": image_id,
                "category_id": rows["class"],
                "bbox": bbox,
                "iscrowd": 0,
                "area": area
            }

            anotations.append(aux)
            
            aux = {"id" : image_id,
                "width":5472,
                "height":3648,
                "file_name":rows.img_name,
                "date_captured": "2021-01-01 00:30:00"
                }
            if new_img:
                imgs_list.append(aux)

                    
        categories = [{"id":0,"name":"Cardamine_bonariensis"},
            {"id":1,"name":"Digitaria_insularis"},
            {"id":2,"name":"Cocos_nucifera"},
            {"id":3,"name":"Dysphania_ambrosioides"},
            {"id":4,"name":"Glycine_max"},
            {"id":5,"name":"Sorghum_halepense"},
            {"id":6,"name":"fundo"}]
    
        final_data =  { "images":imgs_list, "annotations": 
                        anotations, "categories":categories}

        with open(f'{dir}/WEED6C-coco_formated/{name}/{name}_data.json', 'w') as f:
            json.dump(final_data, f, indent=4)
    

def convert_coco_to_yolo(coco_file, output_dir):
    '''
    Função auxiliar para converter o formato das anotações

    '''
    with open(coco_file) as f:
        data = json.load(f)
    


    dir_path = Path(output_dir)

    if dir_path.exists():
        try:
            shutil.rmtree(dir_path)
        except Exception as e:
            print(f"Could not remove {dir_path}: {e}")
    dir_path.mkdir(parents=True, exist_ok=True)

    for image in data['images']:
        annotations = [ann for ann in data['annotations'] if ann['image_id'] == image['id']]
        label_file = os.path.join(output_dir, f"""{image['file_name'].split('.')[0]}.{image['file_name'].split('.')[1]}.{image['file_name'].split('.')[2]}.txt""")
        with open(label_file, 'w') as f:
            for ann in annotations:
                category_id = ann['category_id']   # YOLO classes are 0-indexed
                bbox = ann['bbox']
                x_center = (bbox[0] + bbox[2]/2)/(image['width'])
                y_center = (bbox[1] + bbox[3]/2)/(image['height'])
                width = bbox[2] / image['width']
                height = bbox[3] / image['height']
                f.write(f"{category_id} {x_center} {y_center} {width} {height}\n")


def change_dir(where):
    '''
    Muda imagens entre diretórios
    '''
    if where == "Yolo":
        inicial_path = "/home/eduardocampos/Soybean/WEED6C-coco_formated/"
        final_path = "/home/eduardocampos/Soybean/YOLO_dataset/images"
    if where == "original":
        inicial_path = "/home/eduardocampos/Soybean/YOLO_dataset/images"
        final_path = "/home/eduardocampos/Soybean/WEED6C-coco_formated/"
    for folder in ["test","train","valid"]:
        path = Path(f"{inicial_path}/{folder}")
        for file in path.iterdir():
            if file.suffix.lower() == '.jpg':
                shutil.move(file,f"{final_path}/{folder}")



def move_imgs_origin(inicial_path):

    for folder in ["test","train","valid"]:
        path = Path(f"{inicial_path}/{folder}")
        for file in path.iterdir():
            if file.suffix.lower() == '.jpg':
                try:
                    shutil.move(file,f"/home/eduardocampos/Soybean/WEED6C-Dataset")
                except:
                    continue

