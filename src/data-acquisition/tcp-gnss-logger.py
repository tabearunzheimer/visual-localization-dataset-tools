import socket
import argparse
import datetime
import time
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def tcp_gnss_logger(host, port, output_filename, reconnect_attempts, reconnect_delay):
    """
    Connects to a TCP server (GNSS Master) and logs received data to a file.
    Includes optional reconnection logic.

    Args:
        host (str): The IP address of the GNSS TCP server.
        port (int): The port number of the GNSS TCP server.
        output_filename (str): The path to the output log file.
        reconnect_attempts (int): Number of reconnection attempts (-1 for infinite).
        reconnect_delay (int): Delay in seconds between reconnection attempts.
    """
    attempt_count = 0
    total_bytes_received = 0

    with open(output_filename, 'ab') as f:
        logger.info(f"Logging data to '{output_filename}'. Press Ctrl+C to stop.")
        
        while True: # Loop for connection attempts
            if reconnect_attempts != -1 and attempt_count >= reconnect_attempts:
                logger.error(f"Max reconnection attempts ({reconnect_attempts}) reached. Exiting.")
                break

            if attempt_count > 0:
                logger.info(f"Attempting to reconnect (Attempt {attempt_count}/{'∞' if reconnect_attempts == -1 else reconnect_attempts})...")
                time.sleep(reconnect_delay) # Wait before retrying

            s = None # Initialize socket outside try block
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(10) # Timeout for connection attempt
                s.connect((host, port))
                logger.info(f"Successfully connected to {host}:{port}")
                attempt_count = 0 

                start_time_segment = time.time()
                bytes_received_segment = 0

                while True: # Loop for receiving data
                    data = s.recv(4096) # Receive data in chunks
                    if not data:
                        logger.warning("No more data received. Server may have closed the connection.")
                        break # Break out of data receiving loop, go to reconnection loop
                    
                    f.write(data)
                    bytes_received_segment += len(data)
                    total_bytes_received += len(data)
                    
                    # Print progress every 10 seconds
                    if time.time() - start_time_segment >= 10:
                        logger.info(f"Received {total_bytes_received / (1024*1024):.2f} MB so far (current segment: {bytes_received_segment / (1024*1024):.2f} MB).")
                        start_time_segment = time.time()

            except socket.timeout:
                logger.error(f"Connection to {host}:{port} timed out during connect or receive. Retrying...")
            except ConnectionRefusedError:
                logger.error(f"Connection to {host}:{port} refused. Ensure GNSS Master is active and listening. Retrying...")
            except OSError as e: # Catch OS-level socket errors (e.g., "Network is unreachable")
                logger.error(f"Operating system error during connection: {e}. Retrying...")
            except Exception as e:
                logger.error(f"An unexpected error occurred: {e}. Retrying...")
            finally:
                if s:
                    s.close()
                attempt_count += 1
                
            # If we break out of the inner while True loop, it means connection was lost.
            # The outer while True loop will handle reconnection attempts.
            if reconnect_attempts == 0:
                logger.info("Reconnect attempts disabled. Exiting after first disconnection.")
                break

    logger.info(f"Logging finished. Total bytes received: {total_bytes_received}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Connects to a GNSS TCP Server (e.g., GNSS Master) and logs data.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('host', type=str, help='The IP address of the GNSS TCP server.')
    parser.add_argument('port', type=int, help='The port number of the GNSS TCP server.')
    parser.add_argument(
        '-o', '--output-file', type=str,
        default=f"gnss_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.bin",
        help='Name of the output log file. Default: gnss_log_YYYYMMDD_HHMMSS.bin'
    )
    parser.add_argument(
        '-r', '--reconnect', action='store_true',
        help='Enable automatic reconnection attempts if connection is lost.'
    )
    parser.add_argument(
        '--reconnect-attempts', type=int, default=-1,
        help='Number of reconnection attempts. Use -1 for infinite attempts (default: -1).'
    )
    parser.add_argument(
        '--reconnect-delay', type=int, default=5,
        help='Delay in seconds between reconnection attempts (default: 5).'
    )
    args = parser.parse_args()

    output_dir = Path("./gnss_logs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_file

    if not args.reconnect:
        reconnect_attempts = 0 # No reconnect attempts if flag is not set
    else:
        reconnect_attempts = args.reconnect_attempts

    tcp_gnss_logger(
        args.host,
        args.port,
        str(output_path),
        reconnect_attempts,
        args.reconnect_delay
    )
