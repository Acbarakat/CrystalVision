-- Vincent (19-019R): When Vincent enters the field, choose up to 3 Backups.
-- Freeze them.
-- 《ダル》: Choose 1 Character. Freeze it.
-- Nightmare Shot 《S》《氷》《ダル》: Choose 1 Forward. Deal it 8000 damage.
local CHARACTER = { kind = "Character" }
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        for _, backup in ipairs(ctx:choose_targets({ kind = "Backup", count = 3, up_to = true })) do
            backup:freeze()
        end
    end,
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target(CHARACTER)
            if target then target:freeze() end
        end,
    },
    activated2 = {
        cp_cost = { "Ice" },
        dull_source = true,
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(8000) end
        end,
    },
}
