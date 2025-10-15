#from UTILS.general_utils import get_schema
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import sys


def get_schema(verbose: int = 1) -> str:
  """
  Programatically return schmea given databricks workspace url
  """

  spark = SparkSession.builder.getOrCreate()
  url = spark.conf.get("spark.databricks.workspaceUrl")
  if "adb-6119190421902441" in url: # DEV
    schema = "dna_dev.dna_prod"
  else: # STG + PROD
    schema = "dna"

  if verbose > 0: print(f"{'schema':<15}",f"= {schema}")

  return schema

# Define a function to set the environment dynamically
def get_env_config(env="dev"):
    """
    Returns the catalog and schema based on the given environment.
    
    Args:
        env (str): The environment (e.g., "dev", "stage", "prod").

    Returns:
        dict: Contains catalog and schema for the selected environment.
    """
    env_mapping = {
        "dev": {"catalog": "dna_dev", "schema": "martech"},
        "stage": {"catalog": "dna_stage", "schema": "martech"},
        "prod": {"catalog": "mlops_gdp_prod", "schema": "martech"},
    }
    return env_mapping.get(env, env_mapping["dev"])  # Default to dev if not found


# No longer set env at module level
# Instead, we'll get it from MLflow, command line, or default in get_config/get_databricks_params

# Get schema dynamically - moved up
schema_dynamic = get_schema(verbose=0)      

def get_next_anchor_date(last_date):
    """Get the first day of next month after the last anchor date, 
    but only if it's at least 12 months from current date"""
    
    # Parse the last anchor date
    last_date = datetime.strptime(last_date, '%Y-%m-%d')
    
    # Calculate the standard next date (first day of next month)
    next_date = last_date + relativedelta(months=1)
    next_date = next_date.replace(day=1)
    
    # Check if next date is at least 12 months from current date
    current_date = datetime.now()
    
    # Calculate months difference
    months_diff = ((current_date.year - next_date.year ) * 12 + 
                  current_date.month - next_date.month)
    
    if months_diff < 12:
        print(f"Warning: Next anchor date {next_date.strftime('%Y-%m-%d')} is less than 12 months from current date.")
        print("Skipping generation for this date.")
        return None
    
    return next_date.strftime('%Y-%m-%d')

def get_anchor_dates(mode, output_table):
    """
    Determine anchor dates based on mode and existing data
    """
    required_dates = [
        '2024-01-01', '2023-12-01', '2023-11-01', '2023-10-01',
        '2023-09-01', '2023-08-01', '2023-07-01', '2023-06-01',
        '2023-05-01', '2023-04-01'
    ]
    
    spark = SparkSession.getActiveSession()
    
    if mode.lower() == 'train':
        try:
            # Split the table name into parts
            catalog, schema, table = output_table.split('.')
            print(f"Checking for table: catalog={catalog}, schema={schema}, table={table}")
            
            # Check if table exists using case-insensitive comparison
            tables = spark.sql(f"SHOW TABLES IN {catalog}.{schema}")
            table_exists = tables.filter(
                F.lower(tables.tableName) == table.lower()
            ).count() > 0
            
            print(f"Checking table: {output_table} - {'exists' if table_exists else 'does not exist'}")
            
            if table_exists:
                # Get existing anchor dates and convert to string format
                existing_dates = spark.sql(f"SELECT DISTINCT anchor_date FROM {output_table}").collect()
                existing_dates = [row.anchor_date.strftime('%Y-%m-%d') if hasattr(row.anchor_date, 'strftime') 
                                else row.anchor_date for row in existing_dates]
                print(f"Found existing dates: {existing_dates}")
                
                # Check if all required dates exist
                missing_dates = [date for date in required_dates if date not in existing_dates]
                all_required_exist = len(missing_dates) == 0
                
                if all_required_exist:
                    # Get the most recent date and return next month
                    last_date = max(existing_dates)
                    next_date = get_next_anchor_date(last_date)
                    
                    # If next_date is None (less than 12 months from current date), return empty list
                    if next_date is None:
                        print("No anchor dates to process.")
                        return []
                        
                    print(f"All required dates exist. Running for next date: {next_date}")
                    return [next_date]
                else:
                    print(f"Missing required dates: {missing_dates}")
                    return missing_dates
            else:
                print("Table does not exist. Running for all required dates.")
                return required_dates
                
        except Exception as e:
            print(f"Error checking existing dates: {str(e)}")
            return required_dates
            
    elif mode.lower() == 'inference':
        # For inference, use first day of current month
        current_date = datetime.now()
        
        # Get first day of the current month
        anchor_date = current_date.replace(day=1).strftime('%Y-%m-%d')
        
        # Validate that the date is not in the future
        anchor_date_dt = datetime.strptime(anchor_date, '%Y-%m-%d').date()
        today_dt = datetime.now().date()
        
        if anchor_date_dt > today_dt:
            print(f"WARNING: Future anchor date detected ({anchor_date}), resetting to first day of current month")
            # Use first day of current month based on today's date
            current_month_first_day = today_dt.replace(day=1)
            anchor_date = current_month_first_day.strftime('%Y-%m-%d')
            print(f"Corrected anchor date: {anchor_date}")
        
        return [anchor_date]
    
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'train' or 'inference'")

# Global variable to store config
_global_config = None

def get_config(brand='GAP', mode='train', country='US', env='dev', env_feature_store='DEV'):
    """
    Get configuration based on brand
    
    Args:
        brand: str, Brand name ('GAP', 'AT', etc.)
        mode: str, Mode ('train' or 'inference')
        country: str, Country code ('US', 'CA', etc.)
        env: str, Environment ('dev', 'stage', 'prod')
        env_feature_store: str, Feature store environment ('DEV', 'PROD', 'STAGE')
    Returns:
        dict: Configuration dictionary
    """
    global _global_config
    
    # If config is already set, return it
    if _global_config is not None:
        return _global_config
    
    # Get environment config
    env_config = get_env_config(env)
    catalog = env_config["catalog"]
    schema = env_config["schema"]
    
    output_schema = 'martech'
    output_table_path = f"{catalog}.{output_schema}"
    
    config = {
        # Base parameters
        'mode': mode,
        'env': env,
        'env_feature_store': env_feature_store.upper(),  # Ensure uppercase for feature store env
        'catalog': catalog,
        'input_schema': 'dna_prod',  # Schema for reading feature data
        'output_schema': output_schema,  # Schema for saving results
        'input_table_path': f"{catalog}.dna_prod",  # Full path for reading tables
        'output_table_path': output_table_path,  # Full path for saving tables
        'brand': brand,
        'country': country,
        
        # ADDED: Syndication table configuration
        'syndication_table': f"{catalog}.{schema}.customer_lifetime_value_customer_scores_for_amperity",
        
        # Anchor dates
        'anchor_dates': get_anchor_dates(mode, f"{output_table_path}.{brand}_{country}_Training_Data_CLV_Model"),
        
        # Candidate selection parameters
        'lookback_days': 365,
        'lookahead_days': 365,
        'min_sales': 250.0,
        'min_freq': 2,
        'min_high_freq': 4,
        
        # Time windows for different features
        'time_strings_transactions':  ['last_30d', 'last_30d_lag_30d', 'last_30d_lag_60d', 'last_90d_lag_90d', 'last_90d_lag_180d', 'last_90d_lag_270d'],
        'time_strings_email': ['last_90d'],
        'time_strings_loyalty': ['last_360d'],
        #'time_strings_browse': ['last_6d', 'last_6d_lag_6d', 'last_14d_lag_12d', 'last_30d_lag_26d', 'last_30d_lag_56d'],
        'time_strings_browse': ['last_90d'],
        # Transaction feature parameters
        'tndr': False,
        'source': False,
        'txn_hier': None,
        
        # Browse feature parameters
        'browse_hierarchy_enabled': False,
        
        # Additional feature-specific parameters (optional)
        'demographics_params': {},
        'transaction_params': {},
        'email_params': {},
        'loyalty_params': {},
        'browse_params': {},
        'target_params': {},
        'dep_variable': 'target_sales',
        
        # Model configuration
        'model_type': 'quantile',
        'random_state': 42,
        'test_size': 0.2,
        'validation_size': 0.2,
        
        # Feature engineering parameters
        'lag_periods': [90, 180, 270, 360],
        'rolling_windows': [30, 90, 180, 360],
        
        # Training parameters
        'target_column': 'target_sales_log',
        'customer_key': 'customer_key',
        'date_column': 'anchor_date',
        'quantiles_to_try': [0.1, 0.25, 0.5, 0.75, 0.9]
    }
    
    # Generate dynamic table name based on environment, brand, country, and mode
    output_table_name = f"{config['brand']}_{config['country']}_Training_Data_CLV_Model"
    config['output_table'] = f"{config['output_table_path']}.{output_table_name}"
    
    # Define brand-specific column removal lists
    config[f'remove_columns_{config["brand"]}'] = ['demo_birthdate_static']
    
    print(f"Config Loaded: Environment = {env}, Input Schema = {config['input_schema']}, Output Schema = {config['output_schema']}")
    
    _global_config = config
    return config

# def get_databricks_params():
#     """Get parameters from Databricks widgets or workflow parameters"""
#     try:
#         # First try to get dbutils from Databricks
#         from pyspark.dbutils import DBUtils
#         from pyspark.sql import SparkSession
        
#         spark = SparkSession.getActiveSession()
#         if spark is not None:
#             dbutils = DBUtils(spark)
            
#             # Create widgets for workflow parameters
#             #dbutils.widgets.removeAll()  # Clear any existing widgets
#             dbutils.widgets.text("--brand", "AT", "Brand")
#             dbutils.widgets.text("--country", "US", "Country") 
#             dbutils.widgets.text("--mode", "train", "Mode")
            
#             # Get values from widgets
#             brand = dbutils.widgets.get("--brand")
#             country = dbutils.widgets.get("--country")
#             mode = dbutils.widgets.get("--mode")
            
#             # Remove the '--' prefix if present
#             brand = brand.replace('--', '') if brand.startswith('--') else brand
#             country = country.replace('--', '') if country.startswith('--') else country
#             mode = mode.replace('--', '') if mode.startswith('--') else mode
            
#             print(f"Got parameters from workflow: brand={brand}, country={country}, mode={mode}")
#             return brand, country, mode
            
#     except Exception as e:
#         print(f"Not running in Databricks or error getting parameters: {str(e)}")
#         print("Using default parameters: brand=AT, country=US, mode=train")
#         return "AT", "US", "train"



def get_databricks_params():
    # Try to parse parameters from sys.argv (passed as key=value)
    params = {}
    for arg in sys.argv[1:]:
        if '=' in arg:
            key, value = arg.split('=', 1)
            # Remove any leading dashes
            key = key.lstrip('-')
            params[key] = value
    
    if 'brand' in params and 'country' in params and 'mode' in params and 'env' in params:
        # Use env_feature_store from params if it exists, otherwise default to "DEV"
        env_feature_store = params.get('env_feature_store', 'DEV')
        print(f"Got parameters from sys.argv: {params}")
        return params['brand'], params['country'], params['mode'], params['env'], env_feature_store
    
    # If not found in sys.argv, try to get from widgets
    try:
        from pyspark.dbutils import DBUtils
        from pyspark.sql import SparkSession
        
        spark = SparkSession.getActiveSession()
        if spark is not None:
            dbutils = DBUtils(spark)
            brand = dbutils.widgets.get("brand")
            country = dbutils.widgets.get("country")
            mode = dbutils.widgets.get("mode")
            env = dbutils.widgets.get("env")
            
            # Try to get env_feature_store from widgets, if not available use default "DEV"
            try:
                env_feature_store = dbutils.widgets.get("env_feature_store")
            except:
                env_feature_store = "DEV"
                
            print(f"Got parameters from widgets: brand={brand}, country={country}, mode={mode}, env={env}, env_feature_store={env_feature_store}")
            return brand, country, mode, env, env_feature_store
    except Exception as e:
        print(f"Not running in Databricks or error getting widget parameters: {str(e)}")
    
    # Fallback to defaults if nothing is available
    print("Using default parameters: brand=AT, country=US, mode=train, env=dev, env_feature_store=DEV")
    return "AT", "US", "train", "dev", "DEV"

def initialize_config():
    """Initialize the config with parameters from Databricks or defaults"""
    global _global_config
    if _global_config is None:
        brand, country, mode, env, env_feature_store = get_databricks_params()
        _global_config = get_config(brand=brand, mode=mode, country=country, env=env, env_feature_store=env_feature_store)
    return _global_config

# Initialize config with default values
#_global_config = initialize_config()

# Export the global configuration
#config = _global_config


def parse_args(argv):
    """
    Parse command-line arguments of the form:
        python Data_Prep.py --brand=BR --country=US --mode=train --env=dev --env_feature_store=DEV
    """
    params = {}
    for arg in argv[1:]:
        # Look for an equals sign
        if '=' in arg:
            # Example arg: "--brand=BR"
            key, value = arg.split('=', 1)
            # Remove any leading dashes, e.g. "--brand" -> "brand"
            key = key.lstrip('-')
            params[key] = value
    return params


# Parse command line arguments if running as script
params = parse_args(sys.argv)
brand = params.get("brand", "AT")
country = params.get("country", "US")
mode = params.get("mode", "train")
env = params.get("env", "dev")  # Get env from command line or default to dev
env_feature_store = params.get("env_feature_store", "DEV")  # Get feature store env from command line

print(f"Got brand={brand}, country={country}, mode={mode}, env={env}, env_feature_store={env_feature_store}")
_global_config = get_config(brand=brand, mode=mode, country=country, env=env, env_feature_store=env_feature_store)
config = _global_config
