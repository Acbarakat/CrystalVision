-- Bartz: EX BURST When Bartz enters the field, activate all the Wind
-- Characters you control.
local function activate_wind(ctx)
    for _, target in ipairs(ctx:all_matching({
        kind = "Character", scope = "mine", element = "Wind",
    })) do
        target:activate()
    end
end
return { on_enter = activate_wind, on_ex_burst = activate_wind }
