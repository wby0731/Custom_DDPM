import os
import sys
import time
import json
import tempfile
import datetime

from collections import defaultdict
from contextlib import contextmanager
DEBUG = 10
INFO = 20
WARN = 30
ERROR = 40
DISABLED = 50

class KVWriter(object):
    def write_kvs(self, kvs):
        raise NotImplementedError("write_kvs is not implemented")

class SeqWriter(object):
    def write_seq(self, seq):
        raise NotImplementedError("write_seq is not implemented")

class HumanOutputFormat(KVWriter, SeqWriter):
    def __init__(self, filename_or_file):
        if isinstance(filename_or_file, str):
            self.file = open(filename_or_file, "wt")
            self.own_file = True
        else:
            assert hasattr(filename_or_file, "read"), "expected file or str, got %s" % filename_or_file
            self.file = filename_or_file
            self.own_file = False
    
    def _truncate(self, s):
        max_length = 30
        return s[:max_length - 3] + "..." if len(s) > max_length else s
    
    def write_kvs(self, kvs):
        key_to_str = {}
        for (key, value) in sorted(kvs.items()):
            if hasattr(value, "__float__"):
                value_str = "%-8.3g" % value
            else:
                value_str = str(value)
            key_to_str[self._truncate(key)] = self._truncate(value_str)
        
        if len(key_to_str) == 0:
            print("WARNING: tried to write empty key-value dict")
            return
        else:
            key_width = max(map(len, key_to_str.keys()))
            val_width = max(map(len, key_to_str.values()))
            
        dashes = "-" * (key_width + val_width + 7)
        lines = [dashes]
        
        for (key, value) in sorted(key_to_str.items(), key=lambda kv:kv[0].lower()):
            lines.append("| %s%s | %s%s |" % (key, " " * (key_width - len(key)), value, " " * (val_width - len(value))))
        
        lines.append(dashes)
        
        self.file.write("\n".join(lines) + "\n")
        self.file.flush()
    
    def write_seq(self, seq):
        seq = list(seq)
        for (i, element) in enumerate(seq):
            self.file.write(element)
            if i < len(seq) - 1:
                self.file.write(" ")
        self.file.write("\n")
        self.file.flush()
        
    def close(self):
        if self.own_file:
            self.file.close()
            
class JSONOutputFormat(KVWriter):
    def __init__(self, file_name):
        self.file = open(file_name, "w")
    
    def write_kvs(self, kvs):
        for k, v in sorted(kvs.items()):
            if hasattr(v, "dtype"):
                kvs[k] = float(v)
        
        self.file.write(json.dumps(kvs) + "\n")
        self.file.flush()
    
    def close(self):
        self.file.close()

class CSVOutputFormat(KVWriter):
    def __init__(self, file_name) -> None:
        super().__init__()
        self.file = open(file_name, "w+")
        self.keys = []
        self.sep = ","
    
    def write_kvs(self, kvs):
        extra_keys = list(kvs.keys() - self.keys)
        extra_keys.sort()
        if extra_keys:
            self.keys.extend(extra_keys)
            self.file.seek(0)
            lines = self.file.readlines()
            self.file.seek(0)
            for (i, k) in enumerate(self.keys):
                if i > 0:
                    self.file.write(",")
                self.file.write(k)
            self.file.write("\n")
            for line in lines[1:]:
                self.file.write(line[:-1])
                self.file.write(self.sep * len(extra_keys))
                self.file.write("\n")
        
        for (i, k) in enumerate(self.keys):
            if i > 0:
                self.file.write(",")
            v = kvs.get(k)
            if v is not None:
                self.file.write(str(v))
        
        self.file.write("\n")
        self.file.flush()
    
    def close(self):
        self.file.close()

def make_output_format(format, ev_dir, log_suffix=""):
    os.makedirs(ev_dir, exist_ok=True)
    if format == "stdout":
        return HumanOutputFormat(sys.stdout)
    elif format == "log":
        return HumanOutputFormat(os.path.join(ev_dir, "log%s.txt" % log_suffix))
    elif format == "json":
        return JSONOutputFormat(os.path.join(ev_dir, "progress%s.json" % log_suffix))
    elif format == "csv":
        return CSVOutputFormat(os.path.join(ev_dir, "progress%s.csv" % log_suffix))
    elif format == "tensorboard":
        raise NotImplementedError("Tensorboard output is not implemented yet")
    else:
        raise ValueError("Unknown format specified: %s" % (format, ))

# =====================================================
# API
# =====================================================

def log_kv(key, value):
    get_current().log_kv(key, value)

def log_kv_mean(key, value):
    get_current().log_kv_mean(key, value)
    
def log_kvs(d):
    for (k, v) in d.items():
        log_kv(k, v)

def dump_kvs():
    return get_current().dump_kvs()

def get_kvs():
    return get_current().name_to_val

def debug(*args):
    log(*args, level=DEBUG)

def info(*args):
    log(*args, level=WARN)

def warn(*args):
    log(*args, level=WARN)

def error(*args):
    log(*args, level=ERROR)

def log(*args, level=INFO):
    get_current().log(*args, level=level)

def set_comm(comm):
    get_current().set_comm(comm)

def get_dir():
    return get_current().get_dir()
    
record_tabular = log_kv
dump_tabular = dump_kvs

@contextmanager
def profile_kv(scope_name):
    log_key = "wait_" + scope_name
    t_start = time.time()
    try:
        yield
    finally:
        get_current().name_to_val[log_key] += time.time() - t_start

def profile(n):
    def decorator_with_name(func):
        def func_wrapper(*args, **kwargs):
            with profile_kv(n):
                return func(*args, **kwargs)
        
        return func_wrapper
    return decorator_with_name

# =====================================================
# Backend
# =====================================================


class Logger(object):
    DEFAULT = None
    CURRENT = None
    
    def __init__(self, dir, output_formats, comm=None):
        self.name_to_val = defaultdict(float)
        self.name_to_count = defaultdict(int)
        self.level = INFO
        self.dir = dir
        self.output_formats = output_formats
        self.comm = comm
    
    def log_kv(self, key, value):
        self.name_to_val[key] = value
    
    def log_kv_mean(self, key, value):
        old_value, cnt = self.name_to_val[key], self.name_to_count[key]
        self.name_to_val[key] = old_value * cnt / (cnt + 1) + value / (cnt + 1)
        self.name_to_count[key] = cnt + 1
    
    def dump_kvs(self):
        if self.comm is None:
            d = self.name_to_val
        else:
            d = mpi_weighted_mean(self.comm, {name: (value, self.name_to_count.get(name, 1)) for (name, value) in self.name_to_val.items()})
            
            if self.comm.rank != 0:
                d["dummy"] = 1
        
        out = d.copy()
        for fmt in self.output_formats:
            if isinstance(fmt, KVWriter):
                fmt.write_kvs(d)
        
        self.name_to_val.clear()
        self.name_to_count.clear()
        return out
    
    def log(self, *args, level=INFO):
        if self.level <= level:
            self._do_log(args)
    
    # Configuration
    
    def set_level(self, level):
        self.level = level
    
    def set_comm(self, comm):
        self.comm = comm
    
    def get_dir(self):
        self.dir
        
    def close(self):
        for fmt in self.output_formats:
            fmt.close()
        
    def _do_log(self, args):
        for fmt in self.output_formats:
            if isinstance(fmt, SeqWriter):
                fmt.write_seq(map(str, args))

def get_rank_without_mpi_import():
    for var_name in ["PMI_RANK", "OMPI_COMM_WORLD_RANK"]:
        if var_name in os.environ:
            return int(os.environ[var_name])
    return 0

def mpi_weighted_mean(comm, local_name_to_value_count):
    all_name_to_value_count = comm.gather(local_name_to_value_count)
    if comm.rank == 0:
        name_to_sum = defaultdict(float)
        name_to_count = defaultdict(float)
        
        for n_to_vc in all_name_to_value_count:
            for (name, (value, count)) in n_to_vc.items():
                try:
                    value = float(value)
                except ValueError:
                    if comm.rank == 0:
                        warnings.warn("WARNING: tried to compute mean on non-float {}={}".format(name, value))
                else:
                    name_to_sum[name] += value * count
                    name_to_count[name] += count
        
        return {name: name_to_sum[name] / name_to_count[name] for name in name_to_sum}
    else:
        return {}
    
def configure(dir=None, format_strs=None, comm=None, log_suffix=""):
    if dir is None:
        dir = os.getenv("OPENAI_LOGDIR")
    if dir is None:
        dir = os.path.join(tempfile.gettempdir(), datetime.datetime.now().strftime("openai-%Y-%m-%d-%H-%M-%S-%f"))
    assert isinstance(dir, str)
    
    dir = os.path.expanduser(dir)
    os.makedirs(os.path.expanduser(dir), exist_ok=True)
    
    rank = get_rank_without_mpi_import()
    if rank > 0:
        log_suffix = log_suffix + "-rank%03i" % rank
        
    if format_strs is None:
        if rank == 0:
            format_strs = os.getenv("OPENAI_LOG_FORMAT", "stdout,log,csv").split(",")
        else:
            format_strs = os.getenv("OPENAI_LOG_FORMAT_MPI", "log").split(",")
    
    format_strs = filter(None, format_strs)
    output_formats = [make_output_format(f, dir, log_suffix) for f in format_strs]
    
    Logger.CURRENT = Logger(dir=dir, output_formats=output_formats, comm=comm)
    if output_formats:
        log("Logging to %s" % dir)

def _configure_default_logger():
    configure()
    Logger.DEFAULT = Logger.CURRENT

def reset():
    if Logger.CURRENT is not Logger.DEFAULT:
        Logger.CURRENT.close()
        Logger.CURRENT = Logger.DEFAULT
        log("Reset logger")

def get_current():
    if Logger.CURRENT is None:
        _configure_default_logger()
    return Logger.CURRENT
    
@contextmanager
def scoped_configure(dir=None, format_strs=None, comm=None):
    prev_logger = Logger.CURRENT
    configure(dir=dir, format_strs=format_strs, comm=comm)
    try:
        yield
    finally:
        Logger.CURRENT.close()
        Logger.CURRENT = prev_logger