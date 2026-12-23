-- Rinoa: For each [Category (VIII)] Forward other than Rinoa you control,
-- Rinoa gains +1000 power. When Rinoa is put from the field into the Break
-- Zone, dull all the Forwards opponent controls.
-- Wishing Star 《S》《Ice》《Dull》: Choose 1 Forward and 1 Backup. Dull them and
-- Freeze them.
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { kind = "Forward", category = "VIII", exclude_self = true },
        },
    },
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:dull()
        end
    end,
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local forward = ctx:choose_target({ kind = "Forward" })
            local backup = ctx:choose_target({ kind = "Backup" })
            for _, target in ipairs({ forward, backup }) do
                if target then
                    target:dull()
                    target:freeze()
                end
            end
        end,
    },
}
