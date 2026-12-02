import unittest
from unittest.mock import Mock
import numpy as np
from src.visual_inference import CameraStream, roi_to_voc


class VisualTests(unittest.TestCase):
    def test_roi_conversion(self):
        self.assertEqual(roi_to_voc((0,0,1,1),(500,375)),[1,1,500,375])
        self.assertEqual(roi_to_voc((.2,.1,.6,.5),(100,100)),[21,11,60,50])
        with self.assertRaises(ValueError):roi_to_voc((.6,0,.2,1),(100,100))

    def test_camera_failure_releases_device(self):
        cv=Mock();cap=cv.VideoCapture.return_value;cap.isOpened.return_value=False
        camera=CameraStream(0,cv_module=cv);camera.start();camera.thread.join(2)
        self.assertFalse(camera.thread.is_alive())
        self.assertIsNotNone(camera.read_latest()[1]);cap.release.assert_called_once()

    def test_camera_frame_and_stop(self):
        cv=Mock();cap=cv.VideoCapture.return_value;cap.isOpened.return_value=True
        frame=np.zeros((40,60,3),dtype=np.uint8)
        camera=CameraStream(0,cv_module=cv)
        def read():
            camera.stop();return True,frame
        cap.read.side_effect=read;cv.cvtColor.return_value=frame
        camera.start();camera.thread.join(2)
        image,error=camera.read_latest()
        self.assertIsNone(error);self.assertEqual(image.size,(60,40))
        cap.release.assert_called_once()


if __name__=='__main__':unittest.main()
