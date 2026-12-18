from multiprocessing import Queue, Lock, current_process, get_context
import multiprocessing.synchronize
import enum
import queue
import re
import traceback
import threading
from typing import Type, TypeVar, Generator
import site
import sys
import os
from ..absolute_path import absolute_path
from .future import Future

def _patch_zip_direct_transformers_import():
    # direct_transformers_import() implementation doesn't work when transformers is in a zip archive
    # since it relies on existing file paths. The function appears to ensure the correct root module
    # is obtained when there could be another loadable transformers module or it isn't in any sys.path
    # directory during development testing, both not being a concern in this environment.
    def direct_transformers_import(*_, **__):
        import transformers
        return transformers
    from transformers.utils import import_utils
    import_utils.direct_transformers_import = direct_transformers_import
    from transformers import utils
    utils.direct_transformers_import = direct_transformers_import

def _load_dependencies():
    site.addsitedir(absolute_path(".python_dependencies"))
    deps = sys.path.pop(-1)
    sys.path.insert(0, deps)
    if sys.platform == 'win32':
        # fix for ImportError: DLL load failed while importing cv2: The specified module could not be found.
        # cv2 needs python3.dll, which is stored in Blender's root directory instead of its python directory.
        python3_path = os.path.abspath(os.path.join(sys.executable, "..\\..\\..\\..\\python3.dll"))
        if os.path.exists(python3_path):
            os.add_dll_directory(os.path.dirname(python3_path))

        # fix for OSError: [WinError 126] The specified module could not be found. Error loading "...\dream_textures\.python_dependencies\torch\lib\shm.dll" or one of its dependencies.
        # Allows for shm.dll from torch==2.3.0 to access dependencies from mkl==2021.4.0
        # These DLL dependencies are not in the usual places that torch would look at due to being pip installed to a target directory.
        mkl_bin = absolute_path(".python_dependencies\\Library\\bin")
        if os.path.exists(mkl_bin):
            os.add_dll_directory(mkl_bin)
    
    if os.path.exists(absolute_path(".python_dependencies.zip")):
        sys.path.insert(1, absolute_path(".python_dependencies.zip"))
        _patch_zip_direct_transformers_import()

def check_dependencies_compatibility() -> tuple[bool, str | None]:
    """Check whether `.python_dependencies` exists and matches the running Python ABI."""
    deps_dir = absolute_path(".python_dependencies")
    deps_zip = absolute_path(".python_dependencies.zip")
    has_dir = os.path.isdir(deps_dir) and len(os.listdir(deps_dir)) > 2
    has_zip = os.path.exists(deps_zip)
    if not has_dir and not has_zip:
        return False, "Dependencies are not installed."

    cur_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    cur_tag = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    if has_dir:
        version_file = os.path.join(deps_dir, ".python_version")
        if os.path.isfile(version_file):
            try:
                with open(version_file, "r", encoding="utf-8") as f:
                    found_version = f.read().strip()
                if found_version and found_version != cur_version:
                    return False, f"Dependencies were built for Python {found_version}, but Blender is running Python {cur_version}."
            except OSError:
                pass

        tag_pattern = re.compile(r"\.(cpython-(\d)(\d+))[^.]*\.so$")
        base_depth = deps_dir.rstrip(os.sep).count(os.sep)
        for root, dirs, files in os.walk(deps_dir):
            if root.rstrip(os.sep).count(os.sep) - base_depth >= 3:
                dirs[:] = []
            for filename in files:
                match = tag_pattern.search(filename)
                if match:
                    tag, major, minor = match.groups()
                    if tag != cur_tag:
                        return False, f"Dependencies were built for Python {major}.{minor}, but Blender is running Python {cur_version}."

    return True, None


main_thread_rendering = False
is_actor_process = current_process().name == "__actor__"
if is_actor_process:
    _load_dependencies()
elif {"-b", "-f", "-a"}.intersection(sys.argv):
    main_thread_rendering = True
    import bpy
    def main_thread_rendering_finished():
        # starting without -b will allow Blender to continue running with UI after rendering is complete
        global main_thread_rendering
        main_thread_rendering = False
    bpy.app.timers.register(main_thread_rendering_finished, persistent=True)

class ActorContext(enum.IntEnum):
    """
    The context of an `Actor` object.
    
    One `Actor` instance is the `FRONTEND`, while the other instance is the backend, which runs in a separate process.
    The `FRONTEND` sends messages to the `BACKEND`, which does work and returns a result.
    """
    FRONTEND = 0
    BACKEND = 1

class Message:
    """
    Represents a function signature with a method name, positonal arguments, and keyword arguments.

    Note: All arguments must be picklable.
    """

    def __init__(self, method_name, args, kwargs):
        self.method_name = method_name
        self.args = args
        self.kwargs = kwargs
    
    CANCEL = "__cancel__"
    END = "__end__"

def _start_backend(cls, message_queue, response_queue):
    cls(
        ActorContext.BACKEND,
        message_queue=message_queue,
        response_queue=response_queue
    ).start()

class TracedError(BaseException):
    def __init__(self, base: BaseException, trace: str):
        self.base = base
        self.trace = trace

T = TypeVar('T', bound='Actor')

class Actor:
    """
    Base class for specialized actors.
    
    Uses queues to send actions to a background process and receive a response.
    Calls to any method declared by the frontend are automatically dispatched to the backend.

    All function arguments must be picklable.
    """

    _message_queue: Queue
    _response_queue: Queue
    _lock: multiprocessing.synchronize.Lock

    _shared_instance = None

    # Methods that are not used for message passing, and should not be overridden in `_setup`.
    _protected_methods = {
        "start",
        "close",
        "is_alive",
        "can_use",
        "shared"
    }

    def __init__(self, context: ActorContext, message_queue: Queue = None, response_queue: Queue = None):
        self.context = context
        self._message_queue = message_queue if message_queue is not None else get_context('spawn').Queue(maxsize=1)
        self._response_queue = response_queue if response_queue is not None else get_context('spawn').Queue(maxsize=1)
        self._setup()
        self.__class__._shared_instance = self
    
    def _setup(self):
        """
        Setup the Actor after initialization.
        """
        match self.context:
            case ActorContext.FRONTEND:
                self._lock = Lock()
                for name in filter(lambda name: callable(getattr(self, name)) and not name.startswith("_") and name not in self._protected_methods, dir(self)):
                    setattr(self, name, self._send(name))
            case ActorContext.BACKEND:
                pass

    @classmethod
    def shared(cls: Type[T]) -> T:
        if cls._shared_instance is not None and not cls._shared_instance.is_alive():
            cls.shared_close()
        return cls._shared_instance or cls(ActorContext.FRONTEND).start()

    def start(self: T) -> T:
        """
        Start the actor process.
        """
        match self.context:
            case ActorContext.FRONTEND:
                self.process = get_context('spawn').Process(target=_start_backend, args=(self.__class__, self._message_queue, self._response_queue), name="__actor__", daemon=True)
                main_module = sys.modules["__main__"]
                main_file = getattr(main_module, "__file__", None)
                if main_file == "<blender string>":
                    # Fix for Blender 4.0 not being able to start a subprocess
                    # while previously installed addons are being initialized.
                    try:
                        main_module.__file__ = None
                        self.process.start()
                    finally:
                        main_module.__file__ = main_file
                else:
                    self.process.start()
            case ActorContext.BACKEND:
                os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
                self._backend_loop()
        return self
    
    def close(self):
        """
        Stop the actor process.
        """
        match self.context:
            case ActorContext.FRONTEND:
                process = getattr(self, "process", None)
                if process is not None:
                    try:
                        process.terminate()
                    except Exception:
                        pass
                for q in (getattr(self, "_message_queue", None), getattr(self, "_response_queue", None)):
                    if q is not None:
                        try:
                            q.close()
                        except Exception:
                            pass
            case ActorContext.BACKEND:
                pass
    
    @classmethod
    def shared_close(cls: Type[T]):
        if cls._shared_instance is None:
            return
        cls._shared_instance.close()
        cls._shared_instance = None
    
    def is_alive(self):
        match self.context:
            case ActorContext.FRONTEND:
                process = getattr(self, "process", None)
                return process is not None and process.is_alive()
            case ActorContext.BACKEND:
                return True

    def can_use(self):
        if result := self._lock.acquire(block=False):
            self._lock.release()
        return result

    def _backend_loop(self):
        while True:
            self._receive(self._message_queue.get())

    def _receive(self, message: Message):
        try:
            response = getattr(self, message.method_name)(*message.args, **message.kwargs)
            if isinstance(response, Generator):
                for res in iter(response):
                    extra_message = None
                    try:
                        extra_message = self._message_queue.get(block=False)
                    except:
                        pass
                    if extra_message == Message.CANCEL:
                        break
                    if isinstance(res, Future):
                        def check_cancelled():
                            try:
                                return self._message_queue.get(block=False) == Message.CANCEL
                            except:
                                return False
                        res.check_cancelled = check_cancelled
                        res.add_response_callback(lambda _, res: self._response_queue.put(res))
                        res.add_exception_callback(lambda _, e: self._response_queue.put(RuntimeError(repr(e))))
                        res.add_done_callback(lambda _: None)
                    else:
                        self._response_queue.put(res)
            else:
                self._response_queue.put(response)
        except Exception as e:
            trace = traceback.format_exc()
            try:
                if sys.modules[e.__module__].__file__.startswith(absolute_path(".python_dependencies")):
                    e = RuntimeError(repr(e))
                    # might be more suitable to have specific substitute exceptions for cases
                    # like torch.cuda.OutOfMemoryError for frontend handling in the future
            except (AttributeError, KeyError):
                pass
            self._response_queue.put(TracedError(e, trace))
        self._response_queue.put(Message.END)

    def _send(self, name):
        def _send(*args, _block=False, **kwargs):
            if main_thread_rendering:
                _block = True
            future = Future()
            def _send_thread(future: Future):
                self._lock.acquire()
                try:
                    if not self.is_alive():
                        process = getattr(self, "process", None)
                        exitcode = process.exitcode if process is not None else None
                        raise RuntimeError(
                            f"Generator subprocess is not running (exit code: {exitcode}). Check the console for startup errors."
                        )
                    self._message_queue.put(Message(name, args, kwargs), timeout=5.0)
                    cancel_sent = False

                    while not future.done:
                        if future.cancelled and not cancel_sent:
                            try:
                                self._message_queue.put_nowait(Message.CANCEL)
                            except queue.Full:
                                pass
                            cancel_sent = True
                        try:
                            response = self._response_queue.get(timeout=0.5)
                        except queue.Empty:
                            if not self.is_alive():
                                process = getattr(self, "process", None)
                                exitcode = process.exitcode if process is not None else None
                                raise RuntimeError(
                                    f"Generator subprocess terminated unexpectedly (exit code: {exitcode}). Check the console for details."
                                )
                            continue
                        # NumPy 2 raises on `array == str`; guard the sentinel check.
                        if isinstance(response, str) and response == Message.END:
                            future.set_done()
                        elif isinstance(response, TracedError):
                            response.base.__cause__ = Exception(response.trace)
                            future.set_exception(response.base)
                        elif isinstance(response, Exception):
                            future.set_exception(response)
                        else:
                            future.add_response(response)
                except Exception as e:
                    if not future.done:
                        future.set_exception(e)
                        future.set_done()
                finally:
                    self._lock.release()
            if _block:
                _send_thread(future)
            else:
                thread = threading.Thread(target=_send_thread, args=(future,), daemon=True)
                thread.start()
            return future
        return _send
    
    def __del__(self):
        self.close()