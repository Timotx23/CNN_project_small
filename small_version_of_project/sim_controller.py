from interfaces import ISimController, ICommands, ICameraPreper, IModelLoader, IModel, ICamera
import queue
import threading
from commands import Commands
from feed_data import  ModelLoader, FrameTensorizor, Camera, Model
from camera_prep import CameraPreper 

import time
import model
import torch
import cv2

class UserInputThreading:
    def __init__(self, owner) -> None:
        """This class controlls all threading that happens in the simulation system"""
        self.owner: ISimController = owner
        self.command_queue = queue.Queue()
        
        self.output_queue = queue.Queue()
    def input_listener(self) -> None:
        if self.owner.system_status == False:
            with self.owner.terminal_lock: 
                print("System is off. Enter 'ss' to start the system.")
                
                print("""To Continue:
                                            ss: StartSystem.start_system
                                            es: EndSystem.end_system
                                            st: StartTest.start_test
                                            et: EndTest.end_test
                                            v:  VideoShower.show_video
                                            l:  TerminalOutputManager.lock_terminal
                                            r:  TerminalOutputManager.release_terminal
                                        """)
            
                
        while self.owner.running:
            self.owner.ready_for_input.wait()
            ui = input("Enter command: ").strip()
            if ui:
                self.command_queue.put(ui)

    def process_commands(self) -> None:
        while not self.command_queue.empty():
                cmd = self.command_queue.get()
                self.owner.command_handler.execute(cmd)
                self.owner.ready_for_input.set()
    
    def process_output(self) -> None:

        while not self.output_queue.empty():
            if not self.command_queue.empty():
                break  # prioritize commands
            msg = self.output_queue.get()
            with self.owner.terminal_lock:
                print(msg)

class SimController(ISimController):
    def __init__(self):
        """This class acts as the complete controller of the simulation system it ensures that everything that needs to fed to all classes gets fed etc
        It is also an intermediate step from the actuall calling of my model and the execution
        """
 
        self._prep_threading()
        self._prep_system()
        self._prep_model()
        
    
    def _prep_threading(self) -> None:
        """ This function sets up all the things needed for the threading"""
        self.test_mode = False
        self.system_status = False
        self.running = True
        self.show_recording = False
        self.terminal_lock = threading.Lock()
        self.terminal_mode = "user"
        self.ready_for_input = threading.Event()
        self.ready_for_input.set()
        self.input_queue = UserInputThreading(self)
    
    def _prep_system(self) -> None:
        """ This function sets up the actual system itself in order for the simulation system"""
        self.command_handler: ICommands = Commands(self)
        self.pre_process_camera: ICameraPreper = CameraPreper()
        self.video: cv2.VideoCapture = self.pre_process_camera.open_camera()
    
    
    def _prep_model(self) -> None:
        """ These are the hyper parameters for the CNN model itself """
        self.dropout_prob=0.2
        self.height = 32
        self.width = 32
        self.rgb = 3
        self.device = model.CNN_model.to_devices()
        self.trained_weights = torch.load("model/model_d2.pth", map_location=self.device)
                
    def cameraprocesser(self) -> bool:
        if self.pre_process_camera.get_camera_path() == False:
            raise ValueError("No usable camera could be found.")
        if self.pre_process_camera.open_camera() == False:
            raise ValueError("Unknown camera type.")
        return True
    
   
    def model_loader(self) -> IModel:
        load_model: IModelLoader = Model(self.height, self.width, self.rgb, self.device, self.dropout_prob, self.trained_weights)
        return load_model
    
    def system_setup(self) -> bool:
        if self.cameraprocesser() == True and self.model_loader() != False:
            return True
        raise ValueError("Failed to verify some part of the system")
    
    def system_starter(self) -> None:
        """Starts the threading and the running of the model"""
        input_thread = threading.Thread(target=self.input_queue.input_listener, daemon=True)
        input_thread.start()
        camera: ICamera = Camera(self)
        while self.running:
           self.model_runner(camera)
        

    

    def model_runner(self,camera) -> None:
        self.input_queue.process_commands()
        self.input_queue.process_output()
        camera.get_video(self.input_queue.output_queue, self.show_recording)
        time.sleep(0.01)


    
    
    
            
    
    