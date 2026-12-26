-- Vaan (19-107C): EX BURST When Vaan enters the field, select 1 of the 2
-- following actions.
-- "Choose 1 Forward. Deal it 5000 damage."
-- "Activate all the Backups you control."
local FORWARD = { kind = "Forward" }
local function act(ctx)
    local mode = ctx:select_mode({
        "Deal a Forward 5000 damage.",
        "Activate all your Backups.",
    }, { ctx:has_target(FORWARD), true })
    if mode == 1 then
        local target = ctx:choose_target(FORWARD)
        if target then target:deal_damage(5000) end
    elseif mode == 2 then
        ctx:activate_backups()
    end
end
return { on_enter = act, on_ex_burst = act }
