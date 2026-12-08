-- Black Belt (FFT, Backup): 《Earth》《Dull》: Choose 1 blocking Forward. It
-- gains +1000 power until the end of the turn. No printed timing limit: it
-- needs a blocking Forward still on the field, which exists only from the
-- Block Response through Damage Resolution (CR 10.1.3.6 / 10.1.4.4).
return {
    activated = {
        cp_cost = { "Earth" },
        dull_source = true,
        window = "block_response",
        condition = function(ctx) return ctx:has_blocker() end,
        on_resolve = function(ctx)
            local target = ctx:blocking_forward()
            if target then target:gain_power(1000) end
        end,
    },
}
