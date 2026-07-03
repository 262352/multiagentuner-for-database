#!/bin/bash
# Recover MariaDB from failure
ps aux | grep mysql | grep -v grep | grep -v python | grep -v recover | awk '{print $2}' | xargs kill -9 2>/dev/null
sleep 5
/usr/sbin/mysqld_safe &
