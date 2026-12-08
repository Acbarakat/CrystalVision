-- Mystic (FFT): Put 1 Backup into the Break Zone: Mystic gains +3000 power
-- until the end of the turn.
return {
    activated = {
        sacrifice_backup = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            if source then source:gain_power(3000) end
        end,
    },
}
