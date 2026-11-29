from abc import abstractmethod, ABC
from pathlib import Path

import numpy as np

from src.utils.globals import eras_all_ordered, composers_all_ordered


class DataHandler(ABC):
    def __init__(self, source, class_type, nw_features, threshold):
        self.source = source
        self.class_type = class_type
        if self.class_type == 'period':
            self.key_label = 'period_clarch'
            self.ordered_classes = eras_all_ordered
        elif self.class_type == 'composer':
            self.key_label = 'composer_short'
            self.ordered_classes = composers_all_ordered
        else:
            raise ValueError('Invalid class type')
        self.nw_features = nw_features
        if len(self.nw_features) != 1:
            raise ValueError('nw_features must name exactly one network configuration.')
        self.input_files = [Path(Path(__file__).parent.parent.parent,
                               'data/input', '_'.join([self.source, 'network', nwf['nw_building_method'], nwf['case'],]) +'.csv')
                            for nwf in self.nw_features]
        self.composer_info_file = Path(Path(__file__).parent.parent.parent,'data','composers.csv')
        self.threshold = threshold

        self.df_data_all = None
        self.sample_identifiers = None
        self.stats = None

    @abstractmethod
    def get_dataset(self):
        pass

    def fill_data_stats(self):
        assert(self.df_data_all is not None)
        order = self.ordered_classes
        classes_unique = sorted(np.unique(list(self.df_data_all[self.key_label])), key=lambda x: order.index(x))
        classes = {}
        for cc in classes_unique:
            classes[cc] = np.sum(self.df_data_all[self.key_label]==cc)
        sorted_dict = dict(sorted(classes.items(), key=lambda item: item[1],reverse=True))
        num_samples_per_class = [value for key, value in sorted_dict.items()]
        num_samples = sum(num_samples_per_class)
        dummy_acc = num_samples_per_class[0]/num_samples

        self.stats = {'class_type': self.class_type,
                      'classes_unique': classes_unique,
                      'size_classes': sorted_dict,
                      'num_samples_per_class': num_samples_per_class,
                      'num_samples': sum(num_samples_per_class),
                      'dummy_acc': dummy_acc,
                      'ordered_mapper': {val: ix for ix, val in enumerate(self.ordered_classes)}}