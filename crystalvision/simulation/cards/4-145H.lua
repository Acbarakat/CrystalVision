-- Cloud (4-145H): EX BURST When Cloud enters the field, choose 1 Forward
-- opponent controls. If you control a [Category (VII)] Forward other than
-- Cloud, deal it 7000 damage.
-- Blade Beam 《S》《火》《1》《ダル》: Choose 1 Forward opponent controls. Deal it
-- 8000 damage, and deal 4000 damage to all the other Forwards opponent
-- controls.
local ENEMY = { kind = "Forward", scope = "opponent" }
local function cross_slash(ctx)
    local target = ctx:choose_target(ENEMY)
    if target and ctx:condition({ kind = "Forward", scope = "mine", category = "VII", exclude_self = true, min = 1 }) then
        target:deal_damage(7000)
    end
end

return {
    on_enter = cross_slash,
    on_ex_burst = cross_slash,
    activated = {
        cp_cost = { "Fire", "any" },
        dull_source = true,
        special_discard = true,
        condition = function(ctx) return ctx:has_target(ENEMY) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ENEMY)
            if not target then return end
            local others = {}
            for _, forward in ipairs(ctx:all_matching(ENEMY)) do
                if not forward:same_as(target) then others[#others + 1] = forward end
            end
            target:deal_damage(8000)
            for _, forward in ipairs(others) do forward:deal_damage(4000) end
        end,
    },
}
