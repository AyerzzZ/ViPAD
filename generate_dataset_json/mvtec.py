import os
import json


class MVTecSolver(object):
    CLSNAMES = [
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
        'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    ]

    def __init__(self, root='data/mvtec', class_names=None):
        self.root = root
        self.meta_path = f'{root}/meta.json'
        self.class_names = class_names

    def run(self):
        info = dict(train={}, test={})
        anomaly_samples = 0
        normal_samples = 0
        class_names = self.class_names
        if class_names is None:
            class_names = [
                name for name in os.listdir(self.root)
                if os.path.isdir(os.path.join(self.root, name))
            ]
            class_names.sort()

        for cls_name in class_names:
            cls_dir = f'{self.root}/{cls_name}'
            for phase in ['train', 'test']:
                cls_info = []
                species = os.listdir(f'{cls_dir}/{phase}')
                for specie in species:
                    img_names = os.listdir(f'{cls_dir}/{phase}/{specie}')
                    mask_dir = f'{cls_dir}/ground_truth/{specie}'
                    mask_names = os.listdir(mask_dir) if is_abnormal and os.path.isdir(mask_dir) else None
                    img_names.sort()
                    mask_names.sort() if mask_names is not None else None
                    for idx, img_name in enumerate(img_names):
                        mask_path = ''
                        if is_abnormal and mask_names is not None and idx < len(mask_names):
                            mask_path = f'{cls_name}/ground_truth/{specie}/{mask_names[idx]}'
                        info_img = dict(
                            img_path=f'{cls_name}/{phase}/{specie}/{img_name}',
                            mask_path=mask_path,
                            cls_name=cls_name,
                            specie_name=specie,
                            anomaly=1 if is_abnormal else 0,
                        )
                        cls_info.append(info_img)
                        if phase == 'test':
                            if is_abnormal:
                                anomaly_samples = anomaly_samples + 1
                            else:
                                normal_samples = normal_samples + 1
                info[phase][cls_name] = cls_info
        with open(self.meta_path, 'w') as f:
            f.write(json.dumps(info, indent=4) + "\n")
        print('normal_samples', normal_samples, 'anomaly_samples', anomaly_samples)
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser("Generate MVTec meta.json")
    parser.add_argument("--root", type=str, default="dataset/mvtec_anomaly_detection")
    parser.add_argument("--standard_classes_only", action="store_true",
                        help="use the standard 15 MVTec-AD classes instead of all class folders")
    args = parser.parse_args()

    class_names = MVTecSolver.CLSNAMES if args.standard_classes_only else None
    runner = MVTecSolver(root=args.root, class_names=class_names)
    runner.run()
