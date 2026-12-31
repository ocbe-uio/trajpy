import os.path
import tempfile
import unittest

import numpy as np

import trajpy.trajpy as tj


class TestGeneral(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.RandomState(0)

    def test_init(self):
        """
            test if the trajectory initialization is working properly:
            - initializing the trajectory with an array, a tuple or from file must
            give the same result
            - test if compute_all = True runs without error
        """
        traj = np.zeros((370, 4))
        path = (os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

        init_from_file = tj.Trajectory(path+'/data/samples/sample.csv',
                                       skip_header=1, delimiter=',')
        traj[:, 0] = np.copy(init_from_file._t)
        traj[:, 1:] = np.copy(init_from_file._r)
        t = np.copy(traj[:, 0])
        x, y, z = np.copy(traj[:, 1]), np.copy(traj[:, 2]), np.copy(traj[:, 3])
        init_from_array = tj.Trajectory(traj)
        init_from_tuple = tj.Trajectory((t, x, y, z))
        self.assertEqual(init_from_array._r.all(), init_from_file._r.all())
        self.assertEqual(init_from_tuple._r.all(), init_from_file._r.all())
        self.assertRaises(TypeError, tj.Trajectory, 1.0)

        r = tj.Trajectory(traj)
        r.compute_features

    def test_csv_defaults(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'data', 'samples', 'sample.csv')
        actual = tj.Trajectory(path)
        expected = tj.Trajectory(path, skip_header=1, delimiter=',')
        self.assertEqual(actual._t.shape, (370,))
        self.assertEqual(actual._r.shape, (370, 3))
        np.testing.assert_array_equal(actual._t, expected._t)
        np.testing.assert_array_equal(actual._r, expected._r)
        np.testing.assert_array_equal(actual._r[0], [10, 50, 50])

    def test_csv_explicit_options(self):
        with tempfile.TemporaryDirectory() as directory:
            uppercase = os.path.join(directory, 'single.CSV')
            with open(uppercase, 'w', encoding='utf-8') as file:
                file.write('7,8,9\n')
            single = tj.Trajectory(uppercase, skip_header=0)
            self.assertEqual(single._t.shape, (1,))
            self.assertEqual(single._r.shape, (1, 2))
            np.testing.assert_array_equal(single._t, [7])
            np.testing.assert_array_equal(single._r, [[8, 9]])

            semicolon = os.path.join(directory, 'custom.csv')
            with open(semicolon, 'w', encoding='utf-8') as file:
                file.write('t;x;y\n1;2;3\n4;5;6\n')
            custom = tj.Trajectory(semicolon, delimiter=';')
            np.testing.assert_array_equal(custom._t, [1, 4])
            np.testing.assert_array_equal(custom._r, [[2, 3], [5, 6]])

    def test_txt_whitespace_without_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'trajectory.txt')
            with open(path, 'w', encoding='utf-8') as file:
                file.write('1 2 3\n4 5 6\n')
            actual = tj.Trajectory(path)
            np.testing.assert_array_equal(actual._t, [1, 4])
            np.testing.assert_array_equal(actual._r, [[2, 3], [5, 6]])


if __name__ == '__main__':
    unittest.main()
