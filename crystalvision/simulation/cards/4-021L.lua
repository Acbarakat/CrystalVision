-- Sabin (4-021L): When Sabin enters the field or attacks, choose 1 Forward
-- you control. It cannot be broken this turn.
-- 《火》《1》: Sabin gains +2000 power until the end of the turn. You can only
-- use this ability while Sabin is attacking.
-- Rising Phoenix 《S》《火》《火》《2》: Deal 8000 damage to all Forwards. You can
-- only use this ability while Sabin is attacking.
local function shield(ctx)
    local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
    if target then target:prevent_break() end
end

local function attacking(ctx) return ctx:source_is_attacker() end

return {
    on_enter = shield,
    on_attack = shield,
    activated = {
        cp_cost = { "Fire", "any" },
        window = "attack_declaration",
        condition = attacking,
        on_resolve = function(ctx) ctx:source():gain_power(2000) end,
    },
    activated2 = {
        cp_cost = { "Fire", "Fire", "any", "any" },
        special_discard = true,
        window = "attack_declaration",
        condition = attacking,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
                forward:deal_damage(8000)
            end
        end,
    },
}
