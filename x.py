import threading
def print_infinitely(v,stopper:threading.Event):
    while not stopper.is_set():
        print(v)

stop_event = threading.Event()
t1 = threading.Thread(target=print_infinitely,daemon=True,kwargs={"v":1,"stopper":stop_event})

t1.start()
try:
    while t1.is_alive():
        pass

except KeyboardInterrupt:
    print("Stopping Thread")
    stop_event.set()
    t1.join()
