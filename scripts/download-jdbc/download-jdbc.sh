#!/bin/bash

echo "Waiting for Kafka to be ready..."
cub kafka-ready -b connect:8083 1 60

echo "Downloading jdbc..."

confluent-hub install confluentinc/kafka-connect-jdbc:10.7.4
echo "JDBC installed!"
