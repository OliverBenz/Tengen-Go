#!/usr/bin/perl
# Doxygen input filter: turns GitHub's $...$ and $$...$$ math in Markdown into Doxygen's \f$...\f$ and \f[...\f].
use strict;
use warnings;

local $/;
my $text = <>;
my $open = 1;
$text =~ s/\$\$(.+?)\$\$/\\f[$1\\f]/g;                                 # Display math on one line.
$text =~ s/^(\s*)\$\$\s*$/$1 . (($open = !$open) ? '\f]' : '\f[')/gme; # Block delimiters alternate.
$text =~ s/\{align\*\}/{aligned}/g;                                     # align* needs its own environment, aligned works inside \f[.
$text =~ s/(?<![\\\$])\$([^\$\n]+?)\$/\\f\$$1\\f\$/g;                   # Inline math on one line.
print $text;
