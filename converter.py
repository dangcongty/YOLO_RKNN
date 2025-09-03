import json

import cv2
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import OperatorSetIdProto, helper, shape_inference
from rknn.api import RKNN
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.utils import nms, ops

from utils import letterbox_resize


class YOLOExporter:
    def __init__(self, mode, model_path, 
                 imgsz = 640, 
                 onnx_half = True, 
                 onnx_simplify = True, 
                 onnx_opset = 16,
                 rknn_quant = True,
                 rknn_platform = 'rk3588',
                 rknn_quant_data = 'coco128/data.txt'):
        
        self.mode = mode
        self.model_path = model_path
        self.imgsz = imgsz
        self.onnx_half = onnx_half
        self.onnx_simplify = onnx_simplify
        self.onnx_opset = onnx_opset
        self.rknn_quant = rknn_quant
        self.rknn_platform = rknn_platform
        self.rknn_quant_data = rknn_quant_data


    def pt2onnx(self):
        print('Step 1: Convert raw YOLO model (.pt) to ONNX (.onnx)')
        model = YOLO(self.model_path, task=self.mode)
        model.export(format = 'onnx',
                     half = self.onnx_half,
                     simplify = self.onnx_simplify,
                     opset = self.onnx_opset)
        
        onnx_path = self.model_path.replace('.pt', '.onnx')
        print(f'==> Step 1: Done - ONNX path: {onnx_path}')
        return onnx_path

    def trim_onnx_graph(self, onnx_path):
        print('Step 2: Trim ONNX graph')
        onnx_model = onnx.load(onnx_path)
        inferred_model = shape_inference.infer_shapes(onnx_model)

        # Build a map from value name to ValueInfoProto
        value_info_map = {vi.name: vi for vi in inferred_model.graph.value_info}
        # Also include outputs in case they are not in value_info
        value_info_map.update({vi.name: vi for vi in inferred_model.graph.output})

        output_names = ['/model.21/Concat_3_output_0']
        # Create output ValueInfoProto objects
        new_outputs = []
        for name in output_names:
            vi = value_info_map.get(name)
            if vi is None:
                raise ValueError(f"Could not find shape info for output: {name}")
            # Optionally rename the output (e.g., from '/model...' to 'output1')
            vi.name = name
            new_outputs.append(vi)

        keep_nodes = []
        for node in onnx_model.graph.node:
            keep_nodes.append(node)
            if node.name == '/model.21/Concat_3':
                break
                    
        # Define opset version
        opset = OperatorSetIdProto()
        opset.version = self.onnx_opset

        # Create new graph
        new_graph = helper.make_graph(
            keep_nodes,
            name='trim.onnx',
            inputs=onnx_model.graph.input,
            outputs=new_outputs,
            initializer=onnx_model.graph.initializer,
        )
        # Create and save new model with opset 17
        new_model = helper.make_model(new_graph, opset_imports=[opset])

        trim_onnx_path = f'{onnx_path.replace(".onnx", "_trimmed.onnx")}'
        onnx.save(new_model, trim_onnx_path)
        print(f'==> Step 2: Done - Trim ONNX path: {trim_onnx_path}')
        return trim_onnx_path


    def postprocess(self, classes, img, img_resized, preds):
        preds = torch.from_numpy(preds)

        out1, out0 = torch.split(preds, [64, 80], 1)

        out1 = out1.view((1, 4, 16, -1)).permute(0, 2, 1, 3)
        out1 = torch.softmax(out1, 1)
        weight = torch.arange(16, dtype=torch.float32).view(1, 16, 1, 1)
        out1_conv = F.conv2d(out1, weight, groups=1).view((1, 4, -1))

        out1_0, out1_1 = out1_conv[:, :2], out1_conv[:, 2:]

        grid = self.make_grid()

        out1_0_sub = grid - out1_0
        out1_1_add = grid + out1_1

        out1_sub = out1_1_add - out1_0_sub
        out1_add = out1_1_add + out1_0_sub
        out1_add_divide = out1_add/2
        out1_concat = torch.cat([out1_add_divide, out1_sub], 1)

        scale = torch.tensor([8, ]*80*80 + [16, ]*40*40 + [32, ]*20*20).view((1, -1))
        out1_mul = out1_concat * scale
        out0_sigmoid = torch.sigmoid(out0)

        out_concat = torch.concat([out1_mul, out0_sigmoid], 1)

        pred = nms.non_max_suppression(
            out_concat,
            conf_thres=0.3,
            iou_thres=0.3,
            agnostic=True,
            max_det=50,
            nc=0,
            classes=None,
        )[0]

        pred[:, :4] = ops.scale_boxes(img_resized.shape[1:3], pred[:, :4], img.shape[:2])
        res = Results(img, path='human.jpeg', names=classes, boxes=pred[:, :6])
        return res

    def make_grid(self):
        grid_20x, grid_20y = torch.meshgrid(torch.arange(20)+0.5, torch.arange(20)+0.5)
        grid_40x, grid_40y = torch.meshgrid(torch.arange(40)+0.5, torch.arange(40)+0.5)
        grid_80x, grid_80y = torch.meshgrid(torch.arange(80)+0.5, torch.arange(80)+0.5)

        grid_20 = torch.stack([grid_20y, grid_20x]).flatten(1, 2)
        grid_40 = torch.stack([grid_40y, grid_40x]).flatten(1, 2)
        grid_80 = torch.stack([grid_80y, grid_80x]).flatten(1, 2)

        grid = torch.cat([grid_80, grid_40, grid_20], dim=1).to(torch.float32)
        return grid
    
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    def onnx2rknn(self, trim_onnx_path):
        print('Step 3: Convert Trimmed ONNX to RKNN (.rknn)')

        rknn = RKNN(verbose=False)
        rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=self.rknn_platform)
        # Load model
        print('--> Loading ONNX model')
        ret = rknn.load_onnx(model=trim_onnx_path)
        if ret != 0:
            print('Load model failed!')
            exit(ret)
        print('done')

        # Build model
        print('--> Building model')
        ret = rknn.build(do_quantization=self.rknn_quant, dataset=self.rknn_quant_data)
        if ret != 0:
            print('Build model failed!')
            exit(ret)
        print('done')

        # Export rknn model
        rknn_path = trim_onnx_path.replace('_trimmed.onnx', '.rknn')
        print('--> Export rknn model')
        ret = rknn.export_rknn(rknn_path)
        if ret != 0:
            print('Export rknn model failed!')
            exit(ret)
        print('done')

        print('Testing')
        ret = rknn.init_runtime()
        if ret != 0:
            print('Init runtime failed!')
            exit(ret)

        with open('coco128/classes.json', 'r') as f:
            classes = json.load(f)
        classes = {int(k): v for k, v in classes.items()}

        img = cv2.imread('zidane.jpg')
        size = [640, 640]
        img_resized, aspect_ratio, offset_x, offset_y = letterbox_resize(img, size=[size[1], size[0]], bg_color=114)
        img_resized = img_resized[None, ...]

        preds = rknn.inference(inputs=img_resized)[0]

        res = self.postprocess(classes, img, img_resized, preds)
        res.save('test.jpg')
        # Release
        rknn.release()

    def __call__(self):
        onnx_path = self.pt2onnx()
        trimmed_onnx = self.trim_onnx_graph(onnx_path)
        self.onnx2rknn(trimmed_onnx)


if __name__ == '__main__':
    exporter = YOLOExporter(mode='detect',
                            model_path='yolo_weights/yolo12n.pt',
                            imgsz=640)
    exporter()