from zeroreg.run import parse_args, run_registration

import sys


if __name__ == "__main__":
    run_registration(**parse_args(sys.argv[1:]))

