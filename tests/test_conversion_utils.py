from src.conversion_utils import (
    convert_faiss_indices_to_app_ids,
    convert_list_to_image_indices,
    convert_nested_lists_to_image_indices,
    to_image_index,
)


def test_to_image_index():
    assert to_image_index("img/1/570.jpg") == 570


def test_convert_list_to_image_indices():
    fnames = ["img/2/730.jpg", "img/0/570.jpg"]
    assert convert_list_to_image_indices(fnames) == [570, 730]


def test_convert_nested_lists_to_image_indices():
    nested = [["img/1/730.jpg", "img/0/570.jpg"], ["img/3/250.jpg"]]
    assert convert_nested_lists_to_image_indices(nested) == [[570, 730], [250]]


def test_convert_faiss_indices_to_app_ids_ignores_missing_neighbors():
    indices = [[0, -1, 2], [-1, 1]]
    assert convert_faiss_indices_to_app_ids(indices, [10, 20, 30], [0, 1, 2]) == [
        [10, 30],
        [20],
    ]
