-- Geomancer (4-067C): When Geomancer enters the field, choose 1 Wind Character
-- other than Geomancer you control. Activate it.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({
            kind = "Character", scope = "mine", element = "Wind", exclude_self = true,
        })
        if target then target:activate() end
    end,
}
