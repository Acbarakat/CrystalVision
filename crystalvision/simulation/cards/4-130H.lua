-- Strago (4-130H): EX BURST When Strago enters the field, choose 1 Forward or
-- Monster opponent controls. If you control a [Category (VI)] Forward other
-- than Strago, return it to its owner's hand.
-- Grand Delta 《S》《水》《水》《ダル》: Divide 12000 damage equally among all the
-- Forwards opponent controls (round up to the nearest 1000).
local function lore(ctx)
    local target = ctx:choose_target({
        scope = "opponent", any_of = { { kind = "Forward" }, { kind = "Monster" } },
    })
    if target and ctx:condition({ kind = "Forward", scope = "mine", category = "VI", exclude_self = true, min = 1 }) then
        target:return_to_hand()
    end
end

return {
    on_enter = lore,
    on_ex_burst = lore,
    activated = {
        cp_cost = { "Water", "Water" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local forwards = ctx:all_matching({ kind = "Forward", scope = "opponent" })
            if #forwards == 0 then return end
            local each = math.ceil(12000 / #forwards / 1000) * 1000
            for _, forward in ipairs(forwards) do forward:deal_damage(each) end
        end,
    },
}
