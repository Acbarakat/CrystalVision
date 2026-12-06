-- Garland: Brave; when Garland attacks, it gains +4000 power until end of turn.
return {
    keywords = { "Brave" },
    on_attack = function(ctx)
        ctx:source():gain_power(4000)
    end,
}
