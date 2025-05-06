#!/bin/bash

echo "Waiting for Kafka to be ready..."
cub kafka-ready -b broker:29092 1 60

echo "Creating topics..."

kafka-topics --bootstrap-server broker:29092 --create --if-not-exists --topic manual-input --partitions 1 --replication-factor 1

echo "Topics created!"
