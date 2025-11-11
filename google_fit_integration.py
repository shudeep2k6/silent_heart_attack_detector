from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow, InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from datetime import datetime, timedelta
import pickle
import os.path
import time


class GoogleFitClient:
    def __init__(self, credentials_file='credentials.json', token_file='token.pickle'):
        """Initialize Google Fit client with OAuth2"""

        # Scopes for Google Fit API - request all necessary permissions
        self.SCOPES = [
            'https://www.googleapis.com/auth/fitness.activity.read',
            'https://www.googleapis.com/auth/fitness.heart_rate.read',
            'https://www.googleapis.com/auth/fitness.blood_pressure.read',
            'https://www.googleapis.com/auth/fitness.body.read',
            'https://www.googleapis.com/auth/fitness.sleep.read',
            'https://www.googleapis.com/auth/fitness.oxygen_saturation.read',
            'https://www.googleapis.com/auth/fitness.location.read'
        ]

        self.credentials_file = credentials_file
        self.token_file = token_file
        self.credentials = None
        self.service = None

        # Try to load existing credentials
        self._load_credentials()

    def _load_credentials(self):
        """Load credentials from token file if exists"""
        if os.path.exists(self.token_file):
            with open(self.token_file, 'rb') as token:
                self.credentials = pickle.load(token)

        # Refresh credentials if expired
        if self.credentials and self.credentials.expired and self.credentials.refresh_token:
            try:
                self.credentials.refresh(Request())
                self._save_credentials()
                print("✓ Credentials refreshed")
            except Exception as e:
                print(f"Could not refresh credentials: {e}")
                self.credentials = None

        # Build service if credentials are valid
        if self.credentials and self.credentials.valid:
            self.service = build('fitness', 'v1', credentials=self.credentials)
            print("✓ Google Fit service initialized")

    def _save_credentials(self):
        """Save credentials to file"""
        with open(self.token_file, 'wb') as token:
            pickle.dump(self.credentials, token)

    def authenticate(self):
        """
        Authenticate user via OAuth2 flow
        This opens a browser window for user to authorize
        """
        if not os.path.exists(self.credentials_file):
            raise FileNotFoundError(
                f"\n❌ {self.credentials_file} not found!\n"
                "Please follow these steps:\n"
                "1. Go to https://console.cloud.google.com\n"
                "2. Create a new project or select existing\n"
                "3. Enable Google Fit API\n"
                "4. Create OAuth 2.0 credentials (Desktop app)\n"
                "5. Download credentials.json and place in project root\n"
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            self.credentials_file,
            self.SCOPES
        )

        # Run local server for OAuth callback
        self.credentials = flow.run_local_server(
            port=8080,
            prompt='consent',
            success_message='✓ Authentication successful! You can close this window.'
        )

        # Save credentials
        self._save_credentials()

        # Build service
        self.service = build('fitness', 'v1', credentials=self.credentials)
        print("✓ Successfully authenticated with Google Fit!")

        return True

    def is_authenticated(self):
        """Check if client is authenticated"""
        return self.credentials is not None and self.credentials.valid

    def get_health_data(self, days=7):
        """
        Fetch comprehensive health data from Google Fit
        Returns: dict with all health metrics
        """
        if not self.is_authenticated():
            raise Exception("Not authenticated! Please run authenticate() first.")

        # Calculate time range (in milliseconds)
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)

        start_time_millis = int(start_time.timestamp() * 1000)
        end_time_millis = int(end_time.timestamp() * 1000)

        print(f"\n📊 Fetching health data from {start_time.date()} to {end_time.date()}...")

        data = {
            'period': {
                'start': start_time.isoformat(),
                'end': end_time.isoformat(),
                'days': days
            }
        }

        # Fetch all health metrics
        try:
            data['heart_rate'] = self._get_heart_rate(start_time_millis, end_time_millis)
            print("✓ Heart rate data fetched")
        except Exception as e:
            print(f"⚠ Heart rate: {e}")
            data['heart_rate'] = {'average': None, 'resting_average': None, 'data_points': []}

        try:
            data['steps'] = self._get_steps(start_time_millis, end_time_millis)
            print("✓ Step count data fetched")
        except Exception as e:
            print(f"⚠ Steps: {e}")
            data['steps'] = {'total': None, 'daily_average': None, 'daily_data': []}

        try:
            data['sleep'] = self._get_sleep(start_time_millis, end_time_millis)
            print("✓ Sleep data fetched")
        except Exception as e:
            print(f"⚠ Sleep: {e}")
            data['sleep'] = {'average_hours': None, 'sessions': []}

        try:
            data['calories'] = self._get_calories(start_time_millis, end_time_millis)
            print("✓ Calorie data fetched")
        except Exception as e:
            print(f"⚠ Calories: {e}")
            data['calories'] = {'total': None, 'daily_average': None}

        try:
            data['distance'] = self._get_distance(start_time_millis, end_time_millis)
            print("✓ Distance data fetched")
        except Exception as e:
            print(f"⚠ Distance: {e}")
            data['distance'] = {'total_meters': None, 'daily_average': None}

        try:
            data['weight'] = self._get_weight(start_time_millis, end_time_millis)
            print("✓ Weight data fetched")
        except Exception as e:
            print(f"⚠ Weight: {e}")
            data['weight'] = {'latest': None, 'readings': []}

        # Note: Blood pressure and SpO2 require manual entry in Google Fit
        # They won't have data unless user manually logs them
        try:
            data['blood_pressure'] = self._get_blood_pressure(start_time_millis, end_time_millis)
            print("✓ Blood pressure data fetched")
        except Exception as e:
            print(f"⚠ Blood pressure: {e}")
            data['blood_pressure'] = {'readings': []}

        try:
            data['oxygen_saturation'] = self._get_oxygen_saturation(start_time_millis, end_time_millis)
            print("✓ Oxygen saturation data fetched")
        except Exception as e:
            print(f"⚠ Oxygen saturation: {e}")
            data['oxygen_saturation'] = {'readings': []}

        print("\n✅ Health data retrieval complete!")
        return data

    def _get_heart_rate(self, start_time, end_time):
        """Get heart rate data including resting heart rate"""
        # Data source for heart rate
        heart_rate_source = 'derived:com.google.heart_rate.bpm:com.google.android.gms:merge_heart_rate_bpm'

        dataset_id = f"{start_time}000000-{end_time}000000"

        dataset = self.service.users().dataSources().datasets().get(
            userId='me',
            dataSourceId=heart_rate_source,
            datasetId=dataset_id
        ).execute()

        heart_rates = []

        if 'point' in dataset:
            for point in dataset['point']:
                hr_value = point['value'][0]['fpVal']
                timestamp = int(point['startTimeNanos']) / 1e9

                heart_rates.append({
                    'value': hr_value,
                    'timestamp': datetime.fromtimestamp(timestamp).isoformat()
                })

        # Calculate averages
        if heart_rates:
            avg_hr = sum(hr['value'] for hr in heart_rates) / len(heart_rates)

            # Try to get resting heart rate
            resting_hr_source = 'derived:com.google.heart_rate.bpm:com.google.android.gms:resting_heart_rate'
            try:
                resting_dataset = self.service.users().dataSources().datasets().get(
                    userId='me',
                    dataSourceId=resting_hr_source,
                    datasetId=dataset_id
                ).execute()

                if 'point' in resting_dataset and resting_dataset['point']:
                    resting_hr = resting_dataset['point'][-1]['value'][0]['fpVal']
                else:
                    resting_hr = None
            except:
                resting_hr = None

            return {
                'average': round(avg_hr, 1),
                'resting_average': round(resting_hr, 1) if resting_hr else None,
                'min': round(min(hr['value'] for hr in heart_rates), 1),
                'max': round(max(hr['value'] for hr in heart_rates), 1),
                'data_points': heart_rates[-50:]  # Last 50 points
            }

        return {'average': None, 'resting_average': None, 'data_points': []}

    def _get_steps(self, start_time, end_time):
        """Get step count data"""
        steps_source = 'derived:com.google.step_count.delta:com.google.android.gms:estimated_steps'

        dataset_id = f"{start_time}000000-{end_time}000000"

        dataset = self.service.users().dataSources().datasets().get(
            userId='me',
            dataSourceId=steps_source,
            datasetId=dataset_id
        ).execute()

        daily_steps = {}
        total_steps = 0

        if 'point' in dataset:
            for point in dataset['point']:
                steps = point['value'][0]['intVal']
                timestamp = int(point['startTimeNanos']) / 1e9
                date = datetime.fromtimestamp(timestamp).date().isoformat()

                if date not in daily_steps:
                    daily_steps[date] = 0

                daily_steps[date] += steps
                total_steps += steps

        days = (end_time - start_time) / (1000 * 60 * 60 * 24)
        avg_daily = total_steps / days if days > 0 else 0

        return {
            'total': total_steps,
            'daily_average': round(avg_daily),
            'daily_data': [{'date': date, 'steps': steps} for date, steps in daily_steps.items()]
        }

    def _get_sleep(self, start_time, end_time):
        """Get sleep data from sleep sessions"""
        # Use aggregate API for sleep data
        body = {
            "aggregateBy": [{
                "dataTypeName": "com.google.sleep.segment"
            }],
            "bucketByTime": {"durationMillis": 86400000},  # 1 day buckets
            "startTimeMillis": start_time,
            "endTimeMillis": end_time
        }

        try:
            response = self.service.users().dataset().aggregate(
                userId='me',
                body=body
            ).execute()

            sleep_sessions = []
            total_sleep_minutes = 0

            if 'bucket' in response:
                for bucket in response['bucket']:
                    if 'dataset' in bucket:
                        for dataset in bucket['dataset']:
                            if 'point' in dataset:
                                for point in dataset['point']:
                                    start = int(point['startTimeNanos']) / 1e9
                                    end = int(point['endTimeNanos']) / 1e9
                                    duration_minutes = (end - start) / 60

                                    sleep_sessions.append({
                                        'duration_hours': round(duration_minutes / 60, 2),
                                        'start': datetime.fromtimestamp(start).isoformat(),
                                        'end': datetime.fromtimestamp(end).isoformat()
                                    })

                                    total_sleep_minutes += duration_minutes

            days = (end_time - start_time) / (1000 * 60 * 60 * 24)
            avg_hours = (total_sleep_minutes / 60) / days if days > 0 else 0

            return {
                'average_hours': round(avg_hours, 2),
                'total_hours': round(total_sleep_minutes / 60, 2),
                'sessions': sleep_sessions
            }
        except Exception as e:
            print(f"Sleep data error: {e}")
            return {'average_hours': None, 'sessions': []}

    def _get_calories(self, start_time, end_time):
        """Get calories burned"""
        calories_source = 'derived:com.google.calories.expended:com.google.android.gms:merge_calories_expended'

        dataset_id = f"{start_time}000000-{end_time}000000"

        dataset = self.service.users().dataSources().datasets().get(
            userId='me',
            dataSourceId=calories_source,
            datasetId=dataset_id
        ).execute()

        total_calories = 0

        if 'point' in dataset:
            for point in dataset['point']:
                total_calories += point['value'][0]['fpVal']

        days = (end_time - start_time) / (1000 * 60 * 60 * 24)
        avg_daily = total_calories / days if days > 0 else 0

        return {
            'total': round(total_calories),
            'daily_average': round(avg_daily)
        }

    def _get_distance(self, start_time, end_time):
        """Get distance traveled"""
        distance_source = 'derived:com.google.distance.delta:com.google.android.gms:merge_distance_delta'

        dataset_id = f"{start_time}000000-{end_time}000000"

        dataset = self.service.users().dataSources().datasets().get(
            userId='me',
            dataSourceId=distance_source,
            datasetId=dataset_id
        ).execute()

        total_distance = 0

        if 'point' in dataset:
            for point in dataset['point']:
                total_distance += point['value'][0]['fpVal']

        days = (end_time - start_time) / (1000 * 60 * 60 * 24)
        avg_daily = total_distance / days if days > 0 else 0

        return {
            'total_meters': round(total_distance),
            'total_km': round(total_distance / 1000, 2),
            'daily_average': round(avg_daily),
            'daily_average_km': round(avg_daily / 1000, 2)
        }

    def _get_weight(self, start_time, end_time):
        """Get weight data"""
        weight_source = 'derived:com.google.weight:com.google.android.gms:merge_weight'

        dataset_id = f"{start_time}000000-{end_time}000000"

        dataset = self.service.users().dataSources().datasets().get(
            userId='me',
            dataSourceId=weight_source,
            datasetId=dataset_id
        ).execute()

        weights = []

        if 'point' in dataset:
            for point in dataset['point']:
                weight_kg = point['value'][0]['fpVal']
                timestamp = int(point['startTimeNanos']) / 1e9

                weights.append({
                    'value_kg': round(weight_kg, 2),
                    'timestamp': datetime.fromtimestamp(timestamp).isoformat()
                })

        return {
            'latest': weights[-1]['value_kg'] if weights else None,
            'readings': weights
        }

    def _get_blood_pressure(self, start_time, end_time):
        """Get blood pressure data (manually entered by user)"""
        bp_source = 'derived:com.google.blood_pressure:com.google.android.gms:merged'

        dataset_id = f"{start_time}000000-{end_time}000000"

        try:
            dataset = self.service.users().dataSources().datasets().get(
                userId='me',
                dataSourceId=bp_source,
                datasetId=dataset_id
            ).execute()

            readings = []

            if 'point' in dataset:
                for point in dataset['point']:
                    systolic = point['value'][0]['fpVal']
                    diastolic = point['value'][1]['fpVal']
                    timestamp = int(point['startTimeNanos']) / 1e9

                    readings.append({
                        'systolic': round(systolic),
                        'diastolic': round(diastolic),
                        'timestamp': datetime.fromtimestamp(timestamp).isoformat()
                    })

            if readings:
                avg_systolic = sum(r['systolic'] for r in readings) / len(readings)
                avg_diastolic = sum(r['diastolic'] for r in readings) / len(readings)
            else:
                avg_systolic = None
                avg_diastolic = None

            return {
                'average_systolic': round(avg_systolic) if avg_systolic else None,
                'average_diastolic': round(avg_diastolic) if avg_diastolic else None,
                'readings': readings
            }
        except:
            return {'readings': []}

    def _get_oxygen_saturation(self, start_time, end_time):
        """Get oxygen saturation data (SpO2)"""
        spo2_source = 'derived:com.google.oxygen_saturation:com.google.android.gms:merged'

        dataset_id = f"{start_time}000000-{end_time}000000"

        try:
            dataset = self.service.users().dataSources().datasets().get(
                userId='me',
                dataSourceId=spo2_source,
                datasetId=dataset_id
            ).execute()

            readings = []

            if 'point' in dataset:
                for point in dataset['point']:
                    spo2 = point['value'][0]['fpVal']
                    timestamp = int(point['startTimeNanos']) / 1e9

                    readings.append({
                        'value': round(spo2, 1),
                        'timestamp': datetime.fromtimestamp(timestamp).isoformat()
                    })

            avg = sum(r['value'] for r in readings) / len(readings) if readings else None

            return {
                'average': round(avg, 1) if avg else None,
                'readings': readings
            }
        except:
            return {'readings': []}

    def get_today_summary(self):
        """Get quick summary of today's health data"""
        return self.get_health_data(days=1)
