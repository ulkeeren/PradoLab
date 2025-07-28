import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Lock,Condition,Event
from multiprocessing.sharedctypes import Synchronized 
import numpy as np

def listen(condition:Condition,write_index:Synchronized,shm:SharedMemory,arr_size:int):
    arr = np.ndarray(shape=(arr_size,7),buffer=shm.buf,dtype=np.float64)
    read_index = 0
    try:
        while True:
            with condition:
                condition.wait()
                while read_index < write_index.value:
                    idx = read_index % arr_size
                    print(f"Consumer printing arr[{idx}]")
                    print(arr[idx])
                    read_index += 1

    except KeyboardInterrupt:
        shm.close()

if __name__ == "__main__":

    arr_size = 500
    arr = np.zeros(shape=(arr_size,7),dtype=np.float64)

    shm = SharedMemory(create=True,size=arr.nbytes)
    del arr

    lock = mp.Lock()
    condition = mp.Condition(lock)
    write_index = mp.Value("I",0)

    shared_array = np.ndarray(shape=(arr_size,7),dtype=np.float64,buffer=shm.buf)
    p = mp.Process(target=listen,args=[condition,write_index,shm,arr_size])
    p.start()

    try:
        while True:
            with condition:
                print("Producer is producing")
                shared_array[write_index.value % arr_size] = [1,1,1,1,1,1,1]
                write_index.value += 1
                condition.notify_all()

    except KeyboardInterrupt:
        print("Keyboard Interrupted, shutting down")
        try:
            shm.close()
        except:
            exit()
        
